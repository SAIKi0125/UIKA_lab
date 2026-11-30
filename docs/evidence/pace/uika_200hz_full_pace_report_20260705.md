# UIKA 200Hz Full PACE Motor Identification Report

Date: 2026-07-05

## Run Summary

- Data source: `/home/esd/uika_sweep_logs(2)/uika_sweep_logs`
- Converted data: `Walking_Eagle-Play/data/uika_sim_200hz_20260521`
- Task: `Isaac-Pace-UIKA-v0`
- Isaac Sim environment: `isaac_lab_50`
- Sampling convention: 200 Hz sweep logs, `position_convention=absolute`
- PACE setup: 3 grouped runs, 4 joints per run, 1024 environments per joint, 4096 environments per run
- Iterations: 20 per grouped run
- Runs:
  - Hip: `logs/pace/uika_sim/26_07_05_20-01-22`
  - Thigh: `logs/pace/uika_sim/26_07_05_19-20-46`
  - Calf: `logs/pace/uika_sim/26_07_05_20-15-57`

## Identified Parameters

| Joint | Armature | Viscous damping | Friction | Bias | Delay steps | Delay seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FL_hip_joint | 0.014251016 | 0.002837807 | 0.018038273 | -0.093794197 | 6 | 0.012 |
| FL_thigh_joint | 0.014217399 | 0.002336711 | 0.013646141 | -0.092052884 | 6 | 0.012 |
| FL_calf_joint | 0.023925945 | 0.001588821 | 0.010355398 | 0.035290889 | 6 | 0.012 |
| FR_hip_joint | 0.014131420 | 0.002691776 | 0.017919287 | 0.094102569 | 6 | 0.012 |
| FR_thigh_joint | 0.013819096 | 0.001674354 | 0.009873092 | -0.093451768 | 6 | 0.012 |
| FR_calf_joint | 0.024222745 | 0.002290815 | 0.015262470 | -0.007711932 | 6 | 0.012 |
| RL_hip_joint | 0.013336750 | 0.000891626 | 0.005748361 | -0.002604164 | 6 | 0.012 |
| RL_thigh_joint | 0.012442659 | 0.001915306 | 0.011157677 | -0.093989372 | 5 | 0.010 |
| RL_calf_joint | 0.022859331 | 0.001198500 | 0.007793665 | 0.048811503 | 5 | 0.010 |
| RR_hip_joint | 0.012499551 | 0.000871807 | 0.006325230 | 0.022023439 | 5 | 0.010 |
| RR_thigh_joint | 0.013771501 | 0.003362268 | 0.022234440 | -0.094484143 | 7 | 0.014 |
| RR_calf_joint | 0.022163186 | 0.001509964 | 0.010796309 | 0.049209438 | 5 | 0.010 |

## Training Config Arrays

Joint order:

```python
[
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]
```

Armature:

```python
[0.014251016, 0.014217399, 0.023925945, 0.014131420, 0.013819096, 0.024222745, 0.013336750, 0.012442659, 0.022859331, 0.012499551, 0.013771501, 0.022163186]
```

Viscous damping:

```python
[0.002837807, 0.002336711, 0.001588821, 0.002691776, 0.001674354, 0.002290815, 0.000891626, 0.001915306, 0.001198500, 0.000871807, 0.003362268, 0.001509964]
```

Friction:

```python
[0.018038273, 0.013646141, 0.010355398, 0.017919287, 0.009873092, 0.015262470, 0.005748361, 0.011157677, 0.007793665, 0.006325230, 0.022234440, 0.010796309]
```

Bias:

```python
[-0.093794197, -0.092052884, 0.035290889, 0.094102569, -0.093451768, -0.007711932, -0.002604164, -0.093989372, 0.048811503, 0.022023439, -0.094484143, 0.049209438]
```

Delay steps:

```python
[6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 7, 5]
```

Delay seconds:

```python
[0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.010, 0.010, 0.010, 0.014, 0.010]
```

## Output Files

Final per-joint JSON files are in `logs/pace/uika_sim/` and match:

```text
pace_best_params_uika_sim_200hz_20260521_*_chirp_data_kpdefault_kddefault.json
```

Batch logs:

- `logs/pace/uika_sim/batch_logs/hip_200hz_group_fit.log`
- `logs/pace/uika_sim/batch_logs/thigh_200hz_group_fit.log`
- `logs/pace/uika_sim/batch_logs/calf_200hz_group_fit.log`

## Notes

- This run used the 200 Hz logs from `/home/esd/uika_sweep_logs(2)`, not the older 500 Hz or earlier calf-only logs.
- All joints were identified as single active joints within grouped PACE: each joint had its own 1024 environment population, and the other joints remained locked by the PACE environment configuration.
- JSON metadata was checked after completion: all 12 outputs report `iterations_run=20`, `group_size=1024`, and `num_envs=4096`.

## Direction Validation

PACE data was converted into the `himloco_lab` UIKA coordinate convention from:

- Robot config: `/home/esd/project/himloco_lab/source/himloco_lab/himloco_lab/assets/uika.py`
- URDF: `/home/esd/project/himloco_lab/source/himloco_lab/himloco_lab/assets/uika/urdf/uika_simple_collision.urdf`

Applied CSV-to-PACE sign corrections:

| Joint | Sign |
| --- | ---: |
| FL_hip_joint | +1 |
| FL_thigh_joint | +1 |
| FL_calf_joint | +1 |
| FR_hip_joint | +1 |
| FR_thigh_joint | -1 |
| FR_calf_joint | -1 |
| RL_hip_joint | -1 |
| RL_thigh_joint | +1 |
| RL_calf_joint | +1 |
| RR_hip_joint | -1 |
| RR_thigh_joint | -1 |
| RR_calf_joint | -1 |

After conversion, all target command ranges fall inside the `himloco_lab` URDF joint limits. Without these corrections, `FR_calf_joint`, `RL_hip_joint`, `RR_hip_joint`, and `RR_calf_joint` fall outside their `himloco_lab` limits, and `FR_thigh_joint` / `RR_thigh_joint` use the opposite sign from the `himloco_lab` symmetric thigh convention.
