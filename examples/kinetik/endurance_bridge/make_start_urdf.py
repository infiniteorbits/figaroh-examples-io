"""Give FIGAROH the link-length part of endurance_calib's arm start disturbance.

endurance_calib starts its arm fit at GT * f, one factor f ~ N(1, 11.7e-4) (rng [5, noise seed], recorded as
start_factor in the dump JSON) on every nonzero entry of its arm parameter vector: the link lengths z01, x3, x4, y6
and the joint angle gains s_k (1.0). A URDF has no joint gains, so only the lengths can be given to FIGAROH. In the
space_arm_v3 / kinetik URDF the four lengths are exactly these origin components (found by search against
ForwardKinematics.fk: 0.0000 mm mismatch at f = 1.01):

    j0.z, j1.z (z01), j2.x (x3), j3.x + j4.x (x4), j4.y + j5.y (y6)

The plate-frame twists, the platform mount and the fixed rpy offsets are not disturbed by endurance_calib either.

    python make_start_urdf.py --factor 0.99943 --out kinetik_start.urdf [--urdf nominal.urdf]
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

NOMINAL_URDF = Path(__file__).resolve().parents[1] / "urdf" / "kinetik.urdf"
SCALED = {"j0": "z", "j1": "z", "j2": "x", "j3": "x", "j4": "xy", "j5": "y"}  # joint -> origin components
AXIS = {"x": 0, "y": 1, "z": 2}


def perturb_urdf(nominal: Path, factor: float, out: Path) -> Path:
    tree = ET.parse(nominal)
    found = set()
    for joint in tree.getroot().findall("joint"):
        comps = SCALED.get(joint.get("name"))
        if comps is None:
            continue
        origin = joint.find("origin")
        xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        for c in comps:
            xyz[AXIS[c]] *= factor
        origin.set("xyz", " ".join(repr(v) for v in xyz))
        found.add(joint.get("name"))
    if found != set(SCALED):
        raise SystemExit(f"{nominal} lacks joints {sorted(set(SCALED) - found)}")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--factor", type=float, required=True)
    ap.add_argument("--urdf", type=Path, default=NOMINAL_URDF)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print(perturb_urdf(args.urdf, args.factor, args.out))


if __name__ == "__main__":
    main()
