# KINETIK arm: geometric calibration

The KINETIK arm is the 6-joint docking arm on the Endurance platform. This
example fits its joint offsets and the measurement base / tool frames to the
GMV ground-test measurements, using FIGAROH's geometric calibration. Calibration
is the only task set up here.

| Task | Status |
|---|---|
| Calibration | `calibration.py`, from the GMV ground-test poses |
| Identification, optimal configurations, optimal trajectories | Not set up. The GMV torques are marked "assumed, not checked" (`j0` reads ~1e-15), so there is nothing to validate against. |

## Run

```bash
cd examples/kinetik
python calibration.py --calibrate-only --no-plot      # fit only
python calibration.py --update-model                  # saved .npz -> modified URDF -> FK check
```

Results are archived under `results/runs/kinetik-unspecified/calibration/`
(gitignored). The URDF's meshes live in `models/kinetik_description/` and
resolve through `package_dirs`, so neither `ROS_PACKAGE_PATH` nor
`scripts/fetch_models.py` is needed for this robot.

## Files

| Path | What |
|---|---|
| `urdf/kinetik.urdf` | Arm model, see "Model" below |
| `config/kinetik_unified_config.yaml` | Unified config, calibration only |
| `data/calibration.csv` | 16 poses: `x1..z1, phix1..phiz1, j0..j5` |
| `convert_gmv_data.py` | Rebuilds `data/calibration.csv` from the GMV JSON files |
| `utils/kinetik_tools.py` | `KinetikCalibration` (same cost function as UR10) |
| `calibration.py` | Entry point, same flags as `ur10/calibration.py` |

## Provenance

Ported from the `endurance_calib` repository:

- **Model:** `models/space_arm_v3/space_arm_v3.urdf` (generated there from the
  SRS sim). Only the STL meshes the URDF references were copied.
- **Data:** `data/gmv_groundtest_calib/measure_kinetik_arm_20250314.json`
  (gripper pose in the arm frame, 16 poses) and `joint_values.json` (joint
  angles). Regenerate the CSV with
  `python convert_gmv_data.py <endurance_calib>/data/gmv_groundtest_calib`.

## Model: differences from the source URDF

None of these change forward kinematics (checked: the fit below is identical
with and without them).

- `j0..j5` are `revolute` with placeholder limits of +-2 pi, not `continuous`.
  Pinocchio models a continuous joint with (cos, sin), giving `nq = 12`, and
  FIGAROH indexes configurations by `nq`. Effort and velocity are placeholders
  and unused by calibration.
- The fixed joints `gripper`, `gripper_aruco`, `sh56_aruco` and `sh34_aruco`
  are renamed `<name>_joint`. A joint and a link with one name give two
  Pinocchio frames of that name, so `tool_frame: "gripper"` was ambiguous.
- Mesh filenames are `package://kinetik_description/meshes/...`, and the robot
  is named `kinetik`.

## Data conventions (the non-obvious part)

- **Joint angles:** the URDF angle is `q_gmv + offset`, with
  `offset = (0, -90, 180, 0, 180, 0)` deg from `joint_values.json` and **no sign
  flips**. A search over all 64 sign combinations, with a free base and tool
  transform, makes this the clear winner (17 mm rms, against 108 mm for the next
  best). The older endurance_calib notes give `[1, 1, 1, -1, -1, 1]` for v2 to
  v3 angles. That factor only applies to angles recorded with the v3 axes from
  before the 2026-11-23 j3 / j4 axis flip. The current v3 URDF takes the v2 /
  vendor angles as they are: v2 vs v3 FK at equal angles fit with all +1 signs
  (rms 0.0053) and not with the factor (0.74). So it is not applied here.
- **Orientation columns are roll-pitch-yaw**, not a rotation vector. FIGAROH
  builds poses with `cartesian_to_SE3` (`rpyToMatrix`). The two agree for small
  rotations, but 12 of the 16 poses rotate by more than 20 degrees (up to 170),
  so a rotation-vector CSV gives a useless fit.
- **Frames:** `base_frame: "base"` is the arm base; the GMV "arm frame" is
  rotated about 180 degrees about z from it, which the estimated base transform
  absorbs. `tool_frame: "gripper"`, marker on `j5`.

## Result and limits

`calibration.py --calibrate-only` uses all 16 poses and gives position RMSE
13.8 mm and orientation RMSE 0.40 deg (nominal: 1062 mm, 95 deg, with unknown
frames). For comparison, fitting only the base and tool frames gives 17.2 mm and
1.50 deg.

- **No independent validation.** There is no second acquisition, so
  `validation_data_file` is empty and the validation block falls back to the
  calibration data. Do not quote it as a held-out result.
- **16 poses is few.** The level is `joint_offset` (4 identifiable offsets after
  the base and tool frames absorb `offsetRZ_j0` and `offsetRX_j5`), not
  `full_params`, which would overfit. The residual is still ~14 mm, so the
  measurement noise or an unmodelled error dominates.
- **`--update-model` and the deploy YAML need a core with the axis-sign fix.**
  figaroh 1.2.1 and earlier export wrong offsets for j2, j3 and j4. The
  calibration applies each joint offset along the joint's own axis
  (`calibration_tools.py` multiplies by `_axis_sign`, #205), but the URDF and
  PAL YAML exporters wrote the raw value into the origin with no axis sign.
  j2 (`-Y`), j3 (`-X`) and j4 (`-Y`) have negative axes here, so their exported
  offsets had the wrong sign. Against the measured poses, the calibrated model
  gives 13.8 mm / 0.40 deg and the exported URDF with the same frames gave
  41 mm / 6.5 deg. The built-in "URDF export consistency check" does not catch
  it: it compares the nominal and exported URDF, which differ by the size of the
  correction (~31 mm here). UR10 has positive axes on every joint and is
  unaffected.
  - **Status:** both exporters now apply the axis sign in the core `devel`
    working copy used for this port, with a regression test
    (`tests/unit/test_export_joint_offset_axis_sign.py`). It is not in a
    released version yet, so do not use an exported `kinetik_modified_*.urdf` or
    `master_calibration*.yaml` from an older core.
  - **Check your core:** `python -c "import figaroh.tools.urdf_exporter as u;
    print(hasattr(u, '_joint_offset_axis_sign'))"` prints `True` once the fix
    is present (a private name, only a quick check). With it, the exported URDF
    and the YAML deltas, applied with the estimated base and tool frames, both
    reproduce the calibration (13.80 mm / 0.399 deg, checked).
