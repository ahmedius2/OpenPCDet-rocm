# tools/

Entry points are `train.py` and `test.py`, kept at the top level because every
config, doc and shell history expects them there. Everything else is grouped by
purpose.

```
tools/
├── train.py                  train a model
├── test.py                   evaluate a checkpoint
├── demo.py                   inference demo (needs open3d/mayavi to visualise)
├── cfgs/                     configs: kitti/nuscenes/waymo/once + dataset base
├── eval_utils/               evaluation loop used by train.py and test.py
├── train_utils/              training loop, optimiser/scheduler wiring
├── diagnostics/              verify the install and profile components
├── setup/                    one-off environment/data preparation
└── scripts/                  day-to-day helpers around a run
```

## diagnostics/

Check that the ROCm port is actually correct on this machine. Run these after
building the ops, or when something looks wrong numerically.

| Script | What it checks |
|---|---|
| `rocm_smoke_test.py` | every compiled HIP kernel vs an independent reference — **run this first** |
| `rocm_test_voxelizer.py` | the NumPy voxelizer against a reference implementation |
| `rocm_test_voxelizer_gpu.py` | GPU voxelizer == NumPy voxelizer, plus timings |
| `rocm_test_rotate_iou.py` | the numba CPU rotated-IoU kernel used by the evaluator |
| `rocm_test_kitti_labels.py` | KITTI label/calibration handling and the evaluator |
| `rocm_check_kitti_data.py` | dataset files are complete and not truncated |
| `rocm_infer_test.py` | headless inference (the `demo.py` path without a GUI) |

## setup/

Environment and dataset preparation. Each is a one-off per machine/dataset.

| Script | Purpose |
|---|---|
| `rocm_prepare_kitti.py` | build `kitti_infos_*.pkl` and the GT sampling database |
| `run_with_threads.py` | launch a pcdet script with safe thread caps for ROCm |

## scripts/

Helpers used during a training run, plus the config linter.

| Script | Purpose |
|---|---|
| `check_cfg_consistency.py` | verify a config against the code: registry names, grid maths, and the *measured* BEV feature stride |
| `stop_training.py` | stop the newest run, including its DataLoader workers |
| `resume_training.py` | resume it from the latest checkpoint |
| `rocm_bench_voxelizer_e2e.py` | end-to-end DataLoader throughput measurement |

## Conventions

* Run from the repository root, e.g. `python tools/scripts/stop_training.py`.
  `pcdet` is installed editable, so the scripts work from any directory, but the
  config paths inside some of them are relative to `tools/`.
* `check_cfg_consistency.py` and the diagnostics that touch `pcdet.ops` need the
  compiled extensions to exist; `check_cfg_consistency.py --static-only` does not.
