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
    --group-add video --group-add $(getent group render | cut -d: -f3) \
    --ipc=host --shm-size=16g --user $(id -u):$(id -g) \
    -v /path/to/OpenPCDet:/workspace/OpenPCDet \
    -v /path/to/kitti:/mnt/data \
    -w /workspace/OpenPCDet \
    openpcdet-rocm:snapshot
```

> **The image runs as an unprivileged user, not root.** Pass
> `--user $(id -u):$(id -g)` when bind-mounting so files written in the container
> are owned by you. Without it, outputs created as root become unwritable from
> the host and `rm -rf` on them needs sudo.

> **Note on bind mounts:** the committed image was built from a container that
> bind-mounted the repo at `/workspace/OpenPCDet`. Files under a bind mount are
> *not* part of the image layer, which is why the code + `.so` files were copied
> to `/opt/pcdet-snapshot` before committing. Always pass the GPU devices, or
> `torch.cuda` will not initialise.

## Build from scratch

The build is split in two: `docker build` installs everything that needs no GPU,
and a one-shot script does the GPU-dependent setup.

```shell
# 1. image: toolchain, Python deps, compiled ops, `pip install -e .`
docker build -f docker/rocm.Dockerfile -t openpcdet-rocm \
    --build-arg PYTORCH_ROCM_ARCH=gfx1201 .

# 2. GPU setup, once, in a container that can see the card
docker run --rm -it \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --group-add $(getent group render | cut -d: -f3) \
    --user $(id -u):$(id -g) \
    -v $PWD:/workspace/OpenPCDet -w /workspace/OpenPCDet \
    openpcdet-rocm bash docker/setup_gpu.sh
```

> **Both group-adds are needed when running as `--user`.** On the host
> `/dev/kfd` is owned by `root:render` and `/dev/dri/card0` by `root:video`.
> `--group-add video` alone gets you a device node you cannot open, and
> `torch.cuda.is_available()` silently returns `False`. The image has no `render`
> group, so its gid must be passed numerically as above.

The split exists because `docker build` has no access to the GPU. Anything that
must actually run on the card — the numeric kernel checks and the Triton autotune
warm-up — is therefore in `docker/setup_gpu.sh`, not in the Dockerfile. That also
means the image builds on a machine without an AMD GPU, and the slow checks run
once rather than on every rebuild.

`docker/setup_gpu.sh` is idempotent and does four things:

1. checks `torch.cuda` sees the device (and tells you the right `docker run`
   flags if not);
2. runs `tools/rocm_smoke_test.py` against the compiled kernels;
3. installs the patched spconv-triton that PillarNet needs (skipped if present);
4. warms the Triton autotune cache, so the first training run starts immediately
   instead of spending minutes per op shape.

### The container runs as a non-root user

The image reuses the base image's `ubuntu` account (uid/gid 1000) and gives it
passwordless `sudo`. Always pass `--user $(id -u):$(id -g)` with a bind mount, or
files created in the container will be owned by root and need `sudo` to delete
from the host.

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
PYTORCH_ROCM_ARCH=gfx1201 python3 setup.py build_ext --inplace
pip install -e . --no-build-isolation --no-deps \
    --config-settings editable_mode=compat
```

Note `python3`, not `python` — the base image has no `python` on `PATH`.

**Both** pip flags are required:

* `--no-build-isolation` — the isolated build env has no `torch`.
* `--config-settings editable_mode=compat` — with setuptools >= 64, editable
  installs go through an overlay build environment that shadows
  `/usr/local/lib/python3.12/dist-packages`. `torch` then disappears and the
  build fails with `ModuleNotFoundError: No module named 'torch'` *even with*
  `--no-build-isolation`. The compat mode uses the legacy develop path.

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

### PillarNet (sparse convolution)

PillarNet needs spconv-triton. In an image built from `docker/rocm.Dockerfile` it
is already installed and `SPCONV_DW_SAFE=1` is already exported, so this is all
you need:

```shell
cd tools

# fp32 is the recommended path for PillarNet here (see the note below)
export SPCONV_DW_SAFE=1          # already set in the image; needed if you are not using it
export TRITON_CACHE_DIR=~/.triton/cache   # keep stable: autotune results persist here

python train.py --cfg_file cfgs/kitti_models/pillarnet.yaml \
    --batch_size 8 --epochs 80 --workers 8 --eval_every 5 \
    --skip_nonfinite_grad --extra_tag fp32_bs8
```

`--skip_nonfinite_grad` is a safety net: without it a single non-finite batch is
applied to the weights and silently destroys the run (this happened during
development — AP was 0.0 from epoch 54 onward while the log still looked fine).

Measured on an RX 9070 XT: **7.9 GB peak VRAM** at batch 8 of 17.1 GB, ~0.62 s
per step. The first run per op shape spends a few minutes autotuning Triton
kernels; every later run reuses the cache.

`bf16` also works if you cannot use the patched source
(`--use_amp --amp_dtype bf16`), but fp32 avoids the numerical risk that caused
the NaN described above.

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
* **PillarNet** needs sparse convolution. The image already has
  [spconv-triton](https://github.com/L-Reichardt/spconv-triton) built from patched
  source with `SPCONV_DW_SAFE=1` exported, so both inference and fp32 training
  work out of the box. Do **not** `pip install spconv-triton` over it — the PyPI
  wheel lacks the AMD fix and fp32 sparse conv will abort in LLVM codegen. Its
  first run per op shape spends a few minutes autotuning Triton kernels; keep
  `TRITON_CACHE_DIR` stable so later runs reuse them. Details:
  `docs/SPCONV_TRITON_AMD_PATCH.md`.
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
