"""Case matrix: FIGAROH vs endurance_calib's sequential / combined, same data, same EE score, several seeds.

Per seed (detection noise only, camera start disturbance off, file intrinsics + extrinsics, marker ID 11):

    case          what
    fig_mc2_free  FIGAROH on the plate poses of the >= 2-camera frames (what sequential uses), tool transform fitted
    fig_mc2_known   same, tool transform held at identity
    fig_mc1_free  FIGAROH on the plate poses of all frames incl. single-camera ones (--min-cams 1 in the dump)
    fig_mc1_known   same, tool transform held at identity
    fig_mc2_full  like fig_mc2_known but calibration_level full_params (all six placement parameters per joint: a model
                  about as large as endurance_calib's; tests whether model size explains the gaps); fig_mc1_full likewise
    seq_mc2       endurance_calib sequential.py as is (min_cams 2)
    seq_mc1       sequential.py with min_cams forced to 1 (tools/figaroh/run_baseline.py)
    comb          endurance_calib combined.py as is (min_cams 1)

The score is endurance_calib's EE score (ee_pos_mm + ee_rot_mm, gripper EE at the four ARM_POSES against the GT
arm model): the pipelines' own results line for seq / comb, tools/figaroh/evaluate_urdf.py for the FIGAROH URDFs (checked
equal to get_ee_err on joint offset errors). The "no per-image joint deltas" variant is not a separate case here:
with --encoder-precision 0 --link-position-noise 0 sequential already fits none. It becomes one with arm noise.

    conda run -n figaroh python endurance_bridge/run_matrix.py --out <dir> [--seeds 1 10] [--jobs 4]

Scenarios (--scenario): detonly (default, above), start (+ arm start disturbance: all pipelines start from GT x f; FIGAROH from
the URDF with the four link lengths x f, see make_start_urdf.py; adds comb_np = combined without its arm scale prior),
encoder (+ encoder / link position noise; adds *_nd = the pipelines without per-image joint deltas), armnoise (both).

Resumable: a case whose case.json exists is not rerun (delete the folder to rerun it). Writes <out>/matrix.json (all
results) and <out>/matrix.md (the table). Needs the figaroh env (this script) and endurance_calib's interpreter
(ENDURANCE_PYTHON, ENDURANCE_CALIB, see run_calibration.py).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_calibration as rc  # noqa: E402

# FIGAROH cases: name -> (min_cams of the dump, tool transform, calibration level)
FIG_CASES = {
    "fig_mc2_free": (2, "free", "joint_offset"),
    "fig_mc2_known": (2, "known", "joint_offset"),
    "fig_mc1_free": (1, "free", "joint_offset"),
    "fig_mc1_known": (1, "known", "joint_offset"),
    "fig_mc2_full": (2, "known", "full_params"),
    "fig_mc1_full": (1, "known", "full_params"),
}
# whitened FIGAROH cases (--whiten): name -> (min_cams of the dump, tool transform, calibration level, whitening). Same model as fig_mc*_full;
# corner = constant weights of endurance_calib's plate-corner cost, cov = per-frame pose covariance of its extrinsics solve (run_calibration.py).
# They read their own dumps (dump_mc<N>_cov, with the covariance file, see tools/figaroh/dump_plate_poses.py), same poses as dump_mc<N>.
WHITEN_CASES = {
    "fig_mc2_full_wc": (2, "known", "full_params", "corner"),
    "fig_mc1_full_wc": (1, "known", "full_params", "corner"),
    "fig_mc2_full_wcov": (2, "known", "full_params", "cov"),
    "fig_mc1_full_wcov": (1, "known", "full_params", "cov"),
}
# endurance_calib cases: name -> (pipeline, min_cams override, extra run_baseline.py arguments)
BASE_CASES = {
    "seq_mc2": ("sequential", None, []),
    "seq_mc1": ("sequential", 1, []),
    "comb": ("combined", None, []),
    "seq_mc2_nd": ("sequential", None, ["--no-arm-deltas"]),
    "seq_mc1_nd": ("sequential", 1, ["--no-arm-deltas"]),
    "comb_nd": ("combined", None, ["--no-arm-deltas"]),
    "comb_np": ("combined", None, ["--no-start-prior"]),
}
# scenario -> (switches for the dump / run_baseline tools on top of --detection-only, start disturbance on, cases)
BASIC = [*FIG_CASES, "seq_mc2", "seq_mc1", "comb"]
SCENARIOS = {
    "detonly": ([], False, BASIC),
    "start": (["--start-noise"], True, [*BASIC, "comb_np"]),
    "encoder": (["--encoder-noise"], False, [*BASIC, "seq_mc2_nd", "seq_mc1_nd", "comb_nd"]),
    "armnoise": (["--encoder-noise", "--start-noise"], True, [*BASIC, "seq_mc2_nd", "seq_mc1_nd", "comb_nd", "comb_np"]),
}
CASES = list(dict.fromkeys(c for _, _, cs in SCENARIOS.values() for c in cs))

DEFAULT_DATA = [
    "--indir", "autogen/pipeline/pkgcheck_metalphoto/pool",
    "--cameras", "OS_WAC_1_srspp", "OS_WAC_2_srspp", "OS_WAC_3_srspp",
    "--K-guesses", "1000", "1024", "1000", "1024", "1000", "1024",
    "--gt-detections", "--file-intrinsics", "--file-extrinsics", "--marker-mode", "3", "--detector", "patched",
]


def run_endurance(script: str, args: list[str], log: Path) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [rc.endurance_python(), str(rc.endurance_root() / "tools" / "figaroh" / script), *args]
    with open(log, "w") as f:
        proc = subprocess.run(cmd, cwd=rc.endurance_root(), env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"{script} failed (exit {proc.returncode}), see {log}\n" + "".join(log.read_text().splitlines(True)[-8:]))


def baseline_case(seed: int, d: Path, data: list[str], case: str, flags: list[str]) -> dict:
    pipeline, min_cams, extra = BASE_CASES[case]
    results = d / "results.jsonl"
    results.unlink(missing_ok=True)
    args = ["--pipeline", pipeline, "--detection-only", *flags, *extra, *data, "--noise-seed", str(seed), "--results", str(results)]
    if min_cams is not None:
        args += ["--min-cams", str(min_cams)]
    run_endurance("run_baseline.py", args, d / "run.log")
    line = json.loads(results.read_text().splitlines()[-1])
    t = line["score_terms"]
    return {"n": int(line["n_images"]), "ee_pos_mm": t["ee_pos_mm"], "ee_rot_mm": t["ee_rot_mm"]}


def figaroh_case(seed: int, d: Path, dump: Path, tool: str, level: str, start: bool, whiten: str | None = None) -> dict:
    csv = dump / "calibration_id11.csv"
    factor = json.loads((dump / "plate_poses_id11.json").read_text())["start_factor"] if start else None
    with open(d / "run.log", "w") as f, contextlib.redirect_stdout(f):
        res = rc.calibrate(csv, d, tool, rc.NOMINAL_URDF, level, factor, whiten)
        sc = rc.score(res, d, 11)
    t = sc["score_terms"]
    return {"n": res["n_samples"], "excluded": len(res["excluded_samples"]), "n_params": len(res["param_names"]), "ee_pos_mm": t["ee_pos_mm"],
            "ee_rot_mm": t["ee_rot_mm"], "fit_pos_rmse_mm": res["pos_rmse_mm"]}


def dump_case(seed: int, d: Path, data: list[str], min_cams: int, flags: list[str]) -> None:
    need_cov = d.name.endswith("_cov")
    if (d / "calibration_id11.csv").exists() and (not need_cov or (d / "plate_cov_id11.npy").exists()):
        return
    args = [*data, "--noise-seed", str(seed), "--detection-only", *flags, "--min-cams", str(min_cams), "--out", str(d)]
    run_endurance("dump_plate_poses.py", args, d.with_suffix(".log"))


def run_seed(seed: int, out: Path, data: list[str], scenario: str, whiten: bool = False) -> dict:
    flags, start, cases = SCENARIOS[scenario]
    if whiten:
        cases = [*cases, *WHITEN_CASES]
    sd = out / f"seed{seed}"
    done: dict = {}
    for case in cases:
        d = sd / case
        d.mkdir(parents=True, exist_ok=True)
        f = d / "case.json"
        if f.exists():
            done[case] = json.loads(f.read_text())
            continue
        try:
            if case in FIG_CASES or case in WHITEN_CASES:
                min_cams, tool, level, *wh = (*FIG_CASES[case], None) if case in FIG_CASES else WHITEN_CASES[case]
                dump = sd / f"dump_mc{min_cams}{'_cov' if wh[0] else ''}"
                dump.mkdir(parents=True, exist_ok=True)
                dump_case(seed, dump, data, min_cams, flags)
                res = figaroh_case(seed, d, dump, tool, level, start, wh[0])
            else:
                res = baseline_case(seed, d, data, case, flags)
            res["total"] = res["ee_pos_mm"] + res["ee_rot_mm"]
        except Exception:  # one failing case must not stop the matrix
            res = {"error": traceback.format_exc()[-1500:]}
        f.write_text(json.dumps(res, indent=1))
        done[case] = res
    return done


def table(results: dict[int, dict], cases: list[str]) -> str:
    lines = ["| case | ok / seeds | frames | EE total median | mean | std | min | max | pos mean | rot mean |", "|---|---|---|---|---|---|---|---|---|---|"]
    for case in cases:
        ok = [r[case] for r in results.values() if case in r and "error" not in r[case]]
        if not ok:
            lines.append(f"| {case} | 0 / {len(results)} | | | | | | | | |")
            continue
        tot = np.array([r["total"] for r in ok])
        lines.append(
            f"| {case} | {len(ok)} / {len(results)} | {np.mean([r['n'] for r in ok]):.0f} | {np.median(tot):.3f} | {tot.mean():.3f} | "
            f"{tot.std(ddof=1) if len(tot) > 1 else float('nan'):.3f} | {tot.min():.3f} | {tot.max():.3f} | "
            f"{np.mean([r['ee_pos_mm'] for r in ok]):.3f} | {np.mean([r['ee_rot_mm'] for r in ok]):.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="detonly",
                    help="detonly: detection noise only; start: + arm start disturbance (link lengths); encoder: + encoder / link noise; armnoise: both")
    ap.add_argument("--sim-compensation", action="store_true",
                    help="pass --sim-compensation to every endurance_calib tool (its SIM-TUNED terms: fitted GT find / dropout model, image lag, "
                         "principal point offset, plate scale; and the combined arm prior is then centred on the disturbed start, not on GT)")
    ap.add_argument("--whiten", action="store_true",
                    help="also run the whitened FIGAROH cases (WHITEN_CASES: fig_mc{2,1}_full_wc / _wcov; their dumps carry the pose covariance); "
                         "existing cases of the folder are kept (resumable), the table / matrix.json then include the new ones")
    ap.add_argument("--seeds", type=int, nargs=2, default=[1, 10], metavar=("FIRST", "LAST"))
    ap.add_argument("--jobs", type=int, default=4, help="seeds in parallel (one thread each); endurance_calib's notes cap parallel jobs at the P-cores (6)")
    ap.add_argument("--data-args", nargs=argparse.REMAINDER, default=None,
                    help="replace the dataset / pipeline arguments (default: pkgcheck_metalphoto pool, WACs, GT detections, file intrinsics + extrinsics, ID 11); give last")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = list(args.data_args or DEFAULT_DATA)
    if args.sim_compensation:
        data.append("--sim-compensation")
    seeds = list(range(args.seeds[0], args.seeds[1] + 1))
    cases = SCENARIOS[args.scenario][2] + (list(WHITEN_CASES) if args.whiten else [])
    (out / "setup.json").write_text(json.dumps({"scenario": args.scenario, "sim_compensation": args.sim_compensation, "seeds": seeds, "data_args": data, "cases": cases}, indent=1))

    results: dict[int, dict] = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {s: pool.submit(run_seed, s, out, data, args.scenario, args.whiten) for s in seeds}
        for s, fut in futures.items():
            results[s] = fut.result()
            print(f"seed {s} done: " + ", ".join(f"{c}={results[s][c].get('total', float('nan')):.3f}" for c in cases), flush=True)

    (out / "matrix.json").write_text(json.dumps(results, indent=1))
    md = table(results, cases)
    (out / "matrix.md").write_text(md + "\n")
    print("\n" + md)
    failed = [(s, c) for s, r in results.items() for c, v in r.items() if "error" in v]
    if failed:
        print(f"\n{len(failed)} failed case(s), e.g. seed {failed[0][0]} {failed[0][1]}: see <out>/seed*/<case>/case.json")


if __name__ == "__main__":
    main()
