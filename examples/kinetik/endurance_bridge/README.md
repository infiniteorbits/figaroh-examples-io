# KINETIK x endurance_calib: FIGAROH as the kinematics stage

Calibrates the KINETIK arm in FIGAROH from the plate poses of endurance_calib's extrinsics stage, so the result
can be scored with endurance_calib's own EE score next to its `sequential` / `combined` pipelines.

```
endurance_calib/tools/dump_plate_poses.py   plate poses (CSV) + joint angles
        -> run_calibration.py               FIGAROH calibration, export calibrated URDF
        -> endurance_calib/tools/evaluate_urdf.py   EE score (ee_pos_mm, ee_rot_mm) vs the GT arm model
```

## Run

```bash
# 1. in endurance_calib (its conda env): plate poses of marker ID 11, detection noise only
python tools/dump_plate_poses.py --indir autogen/pipeline/pkgcheck_metalphoto/pool \
    --cameras OS_WAC_1_srspp OS_WAC_2_srspp OS_WAC_3_srspp --K-guesses 1000 1024 1000 1024 1000 1024 \
    --gt-detections --noise-seed 1 --file-intrinsics --file-extrinsics --marker-mode 3 --detector patched \
    --detection-only --out <dump>

# 2. here (figaroh env): calibrate, export, score
cd examples/examples/kinetik
MPLBACKEND=Agg conda run -n figaroh python endurance_bridge/run_calibration.py \
    --csv <dump>/calibration_id11.csv --out <run> --tool free --score
```

`--tool free|known`: estimate the plate-in-`gripper_aruco` transform (6 parameters, mirrors endurance_calib's free
per-plate twist `t6g_11`) or hold it at identity. `--score` calls endurance_calib's interpreter
(`ENDURANCE_CALIB`, default `~/endurance_calib`; `ENDURANCE_PYTHON`, default the `endurance_calib` conda env's python).
Outputs in `<run>`: `config.yaml`, `result.json`, `kinetik_calibrated.urdf`, `score.json`.

## Setup decisions

- **Frames.** The measurement frame is the URDF root `endurance` (the URDF's `base_to_platform` joint is
  endurance_calib's `T_BASE_ARM`), so the base frame is known: `known_baseframe=True`, `base_frame: endurance`. The
  ID 11 plate frame is exactly the URDF frame `gripper_aruco` (`evaluate_urdf.py --selftest`: 0.0000 mm spread), so
  `tool_frame: gripper_aruco`. `known_*frame` are set in Python (not read from YAML), as in the other examples.
- **Model.** `calibration_level: joint_offset`, one 6D marker on `j5`. The URDF is the GT arm model, so the fit starts
  at the truth, like endurance_calib's sequential stage (it never passes `arm_init_noise`).
- **Config location.** `../config/kinetik_endurance_id11_config.yaml` sits next to the other kinetik config on purpose:
  the config parser resolves a template's own `extends` against the top-level file's directory, so a config only
  loads from two levels below `examples/examples/`. `run_calibration.py` therefore parses it and writes a flattened
  per-run `config.yaml`.
- **Score.** The exported URDF (joint offsets in the joint origins; needs the exporter axis-sign fix, #205, which
  the result records as `exporter_axis_sign_fix`) plus the fitted tool pose go through `evaluate_urdf.py`, which
  scores the gripper EE at the four `ARM_POSES` against the GT model, as endurance_calib does.
- **Missing plates.** FIGAROH rejects non-finite observed values (the mask is per posture, not per marker), so only
  one plate, or the frames where all chosen plates were detected, can be used. Hence marker ID 11 alone.
