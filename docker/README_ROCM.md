# Running OpenPCDet on AMD GPUs (ROCm) with Docker

This fork runs OpenPCDet on AMD GPUs. It was developed and validated on an
**AMD Radeon RX 9070 XT (gfx1201)** using the official `rocm/pytorch` container.

The upstream `Dockerfile` / `cu116.Dockerfile` in this folder are the original
NVIDIA images and are kept for reference only — they cannot run on AMD hardware.

---

## Quick start: use the prebuilt snapshot image

A committed image already contains this repo, its hipified/compiled ops and all
Python dependencies. It is self-contained (no mounts required):

```shell
docker run --rm -it \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --ipc=host --shm-size=16g \
    openpcdet-rocm:snapshot
```

Inside the image:

| Path | Contents |
|---|---|
| `/opt/pcdet-snapshot` | self-contained copy of this repo, including compiled ops (`WORKDIR`) |
| `/opt/pcdet-snapshot/SNAPSHOT_INFO.txt` | provenance: base image, GPU target, installed packages |

To use your live working tree and dataset instead (recommended for training):

```shell
docker run --rm -it \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --ipc=host --shm-size=16g \
    -v /path/to/OpenPCDet:/workspace/OpenPCDet \
    -v /path/to/kitti:/mnt/data \
    -w /workspace/OpenPCDet \
    openpcdet-rocm:snapshot
```

> **Note on bind mounts:** the committed image was built from a container that
> bind-mounted the repo at `/workspace/OpenPCDet`. Files under a bind mount are
> *not* part of the image layer, which is why the code + `.so` files were copied
> to `/opt/pcdet-snapshot` before committing. Always pass the GPU devices, or
> `torch.cuda` will not initialise.

## Build from scratch

```shell
docker build -f docker/rocm.Dockerfile -t openpcdet-rocm \
    --build-arg PYTORCH_ROCM_ARCH=gfx1201 .
```

`PYTORCH_ROCM_ARCH` pins the GPU target (find yours with `rocminfo` / `rocm-smi`;
an RX 9070 XT is `gfx1201`). Leaving it unset builds for all visible cards —
portable but slower to compile.

The build runs `setup.py build_ext --inplace`, which hipifies each
`CUDAExtension` source (`x.cu` → `x.hip`, `x.cpp` → `x_hip.cpp`) and compiles it
with `hipcc`, then runs `tools/rocm_smoke_test.py` as a self-check.

### If you build inside an already-running container

A fresh clone contains only CUDA sources — `pcdet.ops.*` cannot import until the
`.so` files exist, so build them **before** importing anything:

```shell
cd /workspace/OpenPCDet
PYTORCH_ROCM_ARCH=gfx1201 python setup.py build_ext --inplace
pip install -e . --no-build-isolation --no-deps
```

`--no-build-isolation` is required. Without it pip builds in an isolated
environment that has no `torch`, and setuptools fails with
`ModuleNotFoundError: No module named 'torch'`.

Re-run `build_ext` after changing anything under `pcdet/ops/`. The artefacts
(`build/`, `*.so`, generated `*.hip`) are gitignored.

## What the image contains

Base image:
`rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0`

| Component | Version |
|---|---|
| Python | 3.12 |
| PyTorch | 2.14.0+rocm10.1.0 |
| HIP | 7.16 |
| hipcc (clang) | 24.0.0git |

apt: `git`, `build-essential`, boost geometry headers, OpenCV dev libs.

pip: `numpy` 2.5.3, `numba` 0.68.1, `tensorboardX` 2.6.5, `tensorboard` 2.21.0,
`easydict` 1.14, `pyyaml` 6.0.3, `scikit-image` 0.26.0, `tqdm`,
`SharedArray` 3.2.4, `opencv-python-headless` 5.1.0.95, `pyquaternion` 0.9.9.
(`shapely` is only used by a development test and can be omitted.)

Deliberately **not** installed, because they have no ROCm support:

* `spconv` — CUDA-only wheels. Replaced by a pure NumPy voxelizer
  (`pcdet/datasets/processor/voxel_generator.py`) plus an optional GPU variant
  (`voxel_generator_torch.py`).
* `torch_scatter` — replaced by `pcdet/utils/scatter_utils.py` (plain torch ops,
  runs on any device).
* `numba.cuda` — the evaluators' rotated-IoU kernel. Replaced by a numba **CPU**
  kernel in `pcdet/utils/rotate_iou_cpu.py` (17× faster than the pure-Python
  fallback it replaced).

Not in the image (mount them): the KITTI dataset and `output/` (checkpoints,
logs, tensorboard files).

## Verify the installation

```shell
# GPU ops vs. independent references
python tools/rocm_smoke_test.py

# NumPy voxelizer vs. a reference implementation
python tools/rocm_test_voxelizer.py

# NumPy vs. GPU voxelizer equivalence + microbenchmark
python tools/rocm_test_voxelizer_gpu.py

# Rotated-IoU kernel (self-IoU, overlap cases, timing)
python tools/rocm_test_rotate_iou.py

# KITTI label/calib handling + evaluator on real label files
python tools/rocm_test_kitti_labels.py --root /path/to/kitti
```

All print a table of checks and exit non-zero on a mismatch.

## Training

```shell
cd tools

# data preparation once (writes kitti_infos_*.pkl and gt_database)
python rocm_prepare_kitti.py --data-path /path/to/kitti --workers 8

# PointPillar is the KITTI-tailored config
python train.py --cfg_file cfgs/kitti_models/pointpillar.yaml \
    --batch_size 4 --epochs 80 --workers 4 --eval_every 5

# evaluate a checkpoint
python test.py --cfg_file cfgs/kitti_models/pointpillar.yaml \
    --batch_size 4 --ckpt ../output/.../checkpoint_epoch_80.pth
```

`--eval_every N` (added in this fork) runs the val evaluation during training
instead of only at the end. The eval loader is built once and reused; building it
per evaluation used to leak DataLoader worker processes (~2 GB each) and OOM the
machine.

`train.py` automatically resumes from the newest checkpoint in the run's `ckpt/`
directory, so after an interruption just re-run the same command.

### Notes and gotchas

* **`--workers` and memory.** Each DataLoader worker holds a copy of the val/train
  dataset. With 4 workers, evaluation pushed container memory to ~9.7 GB on a
  29 GB host. If memory is tight, use `--workers 2`.
* **Do not use `VOXEL_GENERATOR_DEVICE: cuda` with `--workers > 0`.** CUDA/torch
  cannot be re-initialised after a fork, so the GPU voxelizer only works with
  `--workers 0`. The NumPy voxelizer is the default and is faster end-to-end
  because it scales across worker processes (~165 vs ~74 frames/s measured).
* **`--use_amp` works** on ROCm (validated), but was left off for the reference
  PointPillar run.
* **`road_plane`** (`USE_ROAD_PLANE: True`) needs the separate KITTI `planes/`
  archive extracted to `<root>/training/planes/`. Without it, set
  `USE_ROAD_PLANE: False` or you get `KeyError: 'road_plane'`.
* **Model support.** PointPillar, CenterPoint (pillar VFE) and PillarNet. Everything
  else (SECOND, PV-RCNN, Voxel R-CNN, PartA2, VoxelNeXt, DSVT, BEVDet/BEVFusion,
  TransFusion, PointRCNN, CaDDN, MPPNet) was removed — see `docs/INSTALL_ROCM.md`.
* **PillarNet** needs sparse convolution, which on ROCm comes from
  `pip install --no-deps spconv-triton`. Its first run per op shape spends a few
  minutes autotuning Triton kernels; keep `TRITON_CACHE_DIR` stable so later runs
  reuse them.
* **KITTI evaluator performance.** Evaluation spends its time in the rotated-IoU
  overlap matrix, run 3× (bbox/BEV/3D) over 3769 frames. The numba CPU kernel
  handles this in ~11 s; the previous pure-Python fallback took ~221 s.

## Saving your work as an image

Because the repo is bind-mounted, a bare `docker commit` will **not** capture the
compiled ops. Copy them into the image first:

```shell
docker exec openpcdet-rocm bash -lc '
  rm -rf /opt/pcdet-snapshot && mkdir -p /opt/pcdet-snapshot &&
  cd /workspace/OpenPCDet &&
  tar -cf - --exclude=./output --exclude=./data --exclude=./build \
      --exclude=./.git --exclude="*/__pycache__" . |
  tar -xf - -C /opt/pcdet-snapshot'

docker commit \
    --message "OpenPCDet on ROCm: ops built for gfx1201" \
    --change 'WORKDIR /opt/pcdet-snapshot' \
    openpcdet-rocm openpcdet-rocm:snapshot
```

The resulting image is ~40 GB on disk / ~12.5 GB compressed (the base ROCm image
dominates). Verify it standalone:

```shell
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
    -w /opt/pcdet-snapshot openpcdet-rocm:snapshot \
    python tools/rocm_smoke_test.py
```
