#!/usr/bin/env python3
"""Convert the GMV ground-test data of the KINETIK arm into a FIGAROH calibration CSV.

Inputs (from the endurance_calib repository, ``data/gmv_groundtest_calib/``):
  * ``measure_kinetik_arm_20250314.json`` -- 4x4 pose of the gripper in the arm frame, one per pose
  * ``joint_values.json``                 -- joint angles per pose; URDF angle = q + offset

Output: ``data/calibration.csv`` with columns
  ``x1,y1,z1,phix1,phiy1,phiz1,j0,j1,j2,j3,j4,j5``
(position in m, orientation as roll-pitch-yaw in rad (``pin.rpy.matrixToRpy``, the convention FIGAROH's
calibration reads: ``cartesian_to_SE3`` / ``rpyToMatrix``; NOT a rotation vector), joints in rad in the
URDF convention). The joint convention was checked numerically against the v3 URDF (see README).

Usage (from examples/kinetik/):
    python convert_gmv_data.py /path/to/endurance_calib/data/gmv_groundtest_calib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

JOINTS = [f"j{i}" for i in range(6)]
COLUMNS = ["x1", "y1", "z1", "phix1", "phiy1", "phiz1"] + JOINTS


def convert(src: Path) -> pd.DataFrame:
    meas = json.loads((src / "measure_kinetik_arm_20250314.json").read_text())
    joints = json.loads((src / "joint_values.json").read_text())
    frames, poses = meas["frames"], joints["poses"]
    if len(frames) != len(poses):
        raise SystemExit(f"{len(frames)} measured frames but {len(poses)} joint poses")
    offset = np.radians(joints["offset"])
    rows = []
    for frame, pose in zip(frames, poses):
        T = np.array(frame["transform"], dtype=float)
        rpy = pin.rpy.matrixToRpy(T[:3, :3])
        q = np.array(pose["positions"], dtype=float) + offset
        rows.append([*T[:3, 3], *rpy, *q])
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "source", type=Path, help="endurance_calib data/gmv_groundtest_calib directory"
    )
    ap.add_argument("--out", type=Path, default=Path("data/calibration.csv"))
    args = ap.parse_args()
    df = convert(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} poses to {args.out}")


if __name__ == "__main__":
    main()
