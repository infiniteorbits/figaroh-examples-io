"""KINETIK calibration on endurance_calib plate poses, then export + score. One call per case.

Input is the CSV written by endurance_calib's tools/figaroh/dump_plate_poses.py (x1..phiz1 = plate pose in the endurance
world frame, RPY; j0..j5 = joint angles). Steps:

  1. generate a per-run config (config/kinetik_endurance_id11_config.yaml, flattened, with the CSV and sample count)
  2. FIGAROH calibration (known base frame `endurance`; tool frame free or known)
  3. export the calibrated URDF (joint offsets, figaroh.tools.urdf_exporter.export_urdf)
  4. optionally score it with endurance_calib's EE score (tools/figaroh/evaluate_urdf.py, run in its conda env)

Everything lands in --out: config.yaml, result.json, <urdf stem>_calibrated.urdf, score.json (with --score).

    conda run -n figaroh python run_calibration.py --csv <dump>/calibration_id11.csv --out <dir> --tool free --score

--score needs endurance_calib: ENDURANCE_CALIB (default: the superproject this checkout sits in under lib/, else
~/endurance_calib) and ENDURANCE_PYTHON (default: the endurance_calib conda env next to the running env, else
~/miniforge3/envs/endurance_calib/bin/python).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
KINETIK = HERE.parent
SUBMODULE_ROOT = KINETIK.parents[1]  # contains the `examples` package and `models/`
if str(SUBMODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBMODULE_ROOT))
sys.path.insert(0, str(HERE))

from examples.kinetik.utils.kinetik_tools import KinetikCalibration  # noqa: E402
from figaroh.calibration.calibration_tools import calc_updated_fkm  # noqa: E402
from figaroh.tools.robot import load_robot  # noqa: E402
from make_start_urdf import perturb_urdf  # noqa: E402
from figaroh.utils.config_parser import UnifiedConfigParser  # noqa: E402
from figaroh.tools.urdf_exporter import export_urdf  # noqa: E402

BASE_CONFIG = KINETIK / "config" / "kinetik_endurance_id11_config.yaml"
NOMINAL_URDF = KINETIK / "urdf" / "kinetik.urdf"
TOOL_NAMES = ["pEEx_1", "pEEy_1", "pEEz_1", "phiEEx_1", "phiEEy_1", "phiEEz_1"]


class WhitenedKinetik(KinetikCalibration):
    """KinetikCalibration with per-sample whitened residuals (--whiten corner | cov), our own subclass (figaroh-plus' own whitening
    takes one sigma per component and an orthonormal per-sample rotation, no per-sample variances).

    cost_function returns L_i r_i for each sample i, r_i = the body-frame SE(3) log-map residual [dp (m), eps (rad)] of
    BaseCalibration._compute_logmap_residuals (without KINETIK's fixed weights 1.0 / 0.5: L_i replaces them). whiten_L = (n, 6, 6).
    Left as None the stock cost function runs."""
    whiten_L = None

    def cost_function(self, var):
        if self.whiten_L is None:
            return super().cost_function(var)
        PEEe = calc_updated_fkm(self.model, self.data, var, self.q_measured, self.calib_config)
        raw = self._compute_logmap_residuals(self.PEE_measured, PEEe)
        r = np.asarray(raw).reshape(6, -1).T  # (n, 6), DOF-major flat -> per sample
        return np.einsum("nij,nj->ni", self.whiten_L, r).T.ravel()


def whitening_matrices(mode: str, dump: Path, n: int) -> np.ndarray:
    """(n, 6, 6) matrices L_i with ||L_i r_i||^2 the weighted squared residual of sample i.
    corner: constant L = A^1/2, A = 1/4 sum_k G_k^T G_k, G_k = [I, -[r_k]x] (r_k = the plate corners in the plate frame, which is the pose frame
            and NOT centred on the corners, hence the position / rotation coupling): ||L [dp; eps]||^2 = 1/4 sum_k |dp + eps x r_k|^2 =
            the squared distance of the four plate corners (to first order) / 4, the cost endurance_calib's kinematics stage
            minimises (equal weights on every corner coordinate); no per-frame information.
    cov:    L_i = ref * C_i^-1, C_i C_i^T = the frame's pose covariance of the extrinsics solve (dump_plate_poses.py,
            plate_cov_id<ID>.npy, same body-frame coordinates as the residual); ref = median over the frames of the rms position std,
            so the whitened position residuals stay on a metre scale (the fit is scale invariant)."""
    if mode == "corner":
        corners = np.array(json.loads((dump / "plate_poses_id11.json").read_text())["plate_corners"])
        A = np.zeros((6, 6))
        for r in corners:
            Gk = np.hstack((np.eye(3), -np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])))
            A += Gk.T @ Gk / len(corners)
        w, V = np.linalg.eigh(A)
        L = V @ np.diag(np.sqrt(w)) @ V.T
        return np.broadcast_to(L, (n, 6, 6)).copy()
    if mode == "cov":
        cov = np.load(dump / "plate_cov_id11.npy")
        assert len(cov) == n, f"{len(cov)} covariances for {n} samples"
        chol = np.linalg.cholesky(cov)
        ref = np.median(np.sqrt(np.trace(cov[:, :3, :3], axis1=1, axis2=2) / 3))
        return ref * np.linalg.inv(chol)
    raise ValueError(mode)


def write_run_config(out: Path, csv: Path, n_samples: int, level: str) -> Path:
    # the parser resolves a template's own `extends` against the top-level file's directory, so flatten here
    cfg = UnifiedConfigParser(BASE_CONFIG).parse()
    cfg.pop("_metadata", None)
    cfg["tasks"]["calibration"]["data"].update(source_file=str(csv), number_of_samples=n_samples)
    cfg["tasks"]["calibration"]["parameters"]["calibration_level"] = level
    path = out / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def calibrate(csv: Path, out: Path, tool: str, urdf: Path, level: str = "joint_offset", start_factor: float | None = None,
              whiten: str | None = None) -> dict:
    n_samples = len(np.atleast_2d(np.genfromtxt(csv, delimiter=",", skip_header=1)))
    config = write_run_config(out, csv, n_samples, level)
    if start_factor is not None:  # nominal model = the disturbed start of endurance_calib's arm fit (link lengths)
        urdf = perturb_urdf(urdf, start_factor, out / f"{urdf.stem}_start.urdf")
    robot = load_robot(str(urdf), package_dirs=str(SUBMODULE_ROOT / "models"), load_by_urdf=True)
    calib = WhitenedKinetik(robot, str(config))
    calib.calib_config["known_baseframe"] = True
    calib.calib_config["known_tipframe"] = tool == "known"
    calib.initialize()
    if whiten:  # whitening data live next to the CSV (dump_plate_poses.py)
        calib.whiten_L = whitening_matrices(whiten, csv.parent, calib.calib_config["NbSample"])
    result = calib.solve(plotting=False, enable_logging=False, html_report=False, report=True)
    names = list(calib.calib_config["param_name"])
    params = {n: float(v) for n, v in zip(names, result.x)}
    metrics = calib.evaluation_metrics
    overall = metrics["per_dof_stats"]["overall"]

    exported = export_urdf(str(urdf), params, output_path=str(out / f"{NOMINAL_URDF.stem}_calibrated.urdf"))
    return {
        "csv": str(csv),
        "tool": tool,
        "level": level,
        "whiten": whiten,
        "start_factor": start_factor,
        "n_samples": n_samples,
        "excluded_samples": [int(i) for i in metrics.get("excluded_samples", [])],
        "param_names": names,
        "params": params,
        "tool_pose": [params.get(n, 0.0) for n in TOOL_NAMES],  # plate in gripper_aruco, x y z roll pitch yaw
        "pos_rmse_mm": float(overall["pos_rmse_mm"]),
        "orient_rmse_deg": float(overall["orient_rmse_deg"]),
        "urdf": exported,
        "exporter_axis_sign_fix": hasattr(sys.modules["figaroh.tools.urdf_exporter"], "_joint_offset_axis_sign"),
    }


def endurance_root() -> Path:
    """ENDURANCE_CALIB, else the superproject this checkout sits in (lib/figaroh-examples/examples/kinetik/endurance_bridge
    -> four levels up), else ~/endurance_calib."""
    if "ENDURANCE_CALIB" in os.environ:
        return Path(os.environ["ENDURANCE_CALIB"]).expanduser()
    repo = HERE.parents[4] if len(HERE.parents) > 4 else None
    if repo is not None and (repo / "tools" / "figaroh" / "evaluate_urdf.py").exists():
        return repo
    return Path("~/endurance_calib").expanduser()


def endurance_python() -> str:
    """ENDURANCE_PYTHON, else the endurance_calib conda env next to the running interpreter's env, else ~/miniforge3."""
    if "ENDURANCE_PYTHON" in os.environ:
        return os.environ["ENDURANCE_PYTHON"]
    sibling = Path(sys.executable).resolve().parents[2] / "endurance_calib" / "bin" / "python"  # <envs>/<this env>/bin/python
    if sibling.exists():
        return str(sibling)
    return str(Path("~/miniforge3/envs/endurance_calib/bin/python").expanduser())


def score(res: dict, out: Path, marker_id: int) -> dict:
    cmd = [
        endurance_python(), str(endurance_root() / "tools" / "figaroh" / "evaluate_urdf.py"),
        "--urdf", res["urdf"], "--frame", "gripper_aruco", "--root", "endurance", "--base-pose", *["0"] * 6,
        "--tool-pose", *[repr(v) for v in res["tool_pose"]], "--marker-id", str(marker_id), "--json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"scoring failed:\n{proc.stderr[-2000:]}")
    line = [l for l in proc.stdout.splitlines() if l.startswith("{")][-1]
    sc = json.loads(line)
    (out / "score.json").write_text(json.dumps(sc, indent=1))
    return sc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tool", choices=["free", "known"], default="free")
    ap.add_argument("--level", choices=["joint_offset", "full_params"], default="joint_offset",
                    help="joint_offset: one offset per joint; full_params: all six placement parameters per joint (a model about as large as endurance_calib's)")
    ap.add_argument("--start-factor", type=float, default=None,
                    help="start from the disturbed arm of endurance_calib (start_factor of the dump JSON): link lengths x factor, see make_start_urdf.py")
    ap.add_argument("--whiten", choices=["corner", "cov"], default=None,
                    help="whiten the pose residuals (WhitenedKinetik): corner = endurance_calib's plate-corner cost, cov = per-frame pose covariance "
                         "from the dump (needs plate_cov_id11.npy next to the CSV, written by tools/figaroh/dump_plate_poses.py)")
    ap.add_argument("--urdf", type=Path, default=NOMINAL_URDF, help="nominal URDF (default: the kinetik example's)")
    ap.add_argument("--score", action="store_true", help="score the calibrated URDF with endurance_calib's EE score")
    ap.add_argument("--marker-id", type=int, default=11)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    res = calibrate(args.csv.resolve(), args.out.resolve(), args.tool, args.urdf.resolve(), args.level, args.start_factor, args.whiten)
    if args.score:
        res["score"] = score(res, args.out.resolve(), args.marker_id)
    (args.out / "result.json").write_text(json.dumps(res, indent=1))

    print(f"\n{res['n_samples']} samples, excluded {res['excluded_samples']}, tool {res['tool']}, level {res['level']}, exporter axis-sign fix: "
          f"{res['exporter_axis_sign_fix']}")
    print(f"fit residual: {res['pos_rmse_mm']:.3f} mm, {res['orient_rmse_deg']:.4f} deg")
    if "score" in res:
        t = res["score"]["score_terms"]
        print(f"EE score: ee_pos_mm {t['ee_pos_mm']:.4f}  ee_rot_mm {t['ee_rot_mm']:.4f}  total {res['score']['score_ee']:.4f}")
    print(f"-> {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
