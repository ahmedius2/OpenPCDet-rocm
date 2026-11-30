# Running OpenPCDet on AMD GPUs (ROCm) with Docker

This fork runs OpenPCDet on AMD GPUs. It was developed and validated on an
**AMD Radeon RX 9070 XT (gfx1201)** using the official `rocm/pytorch` container.

The upstream `Dockerfile` / `cu116.Dockerfile` in this folder are the original
NVIDIA images and are kept for reference only — they cannot run on AMD hardware.

---

## Quick start

The container mounts a **shared folder** that holds all source checkouts, plus a
separate mount for datasets. The image itself contains no source code.

```shell
# 1. build the image (no GPU and no repository needed)
docker build -f docker/rocm.Dockerfile -t openpcdet-rocm \
    --build-arg PYTORCH_ROCM_ARCH=gfx1201 .

# 2. start a container over the shared folder
docker run -d --name openpcdet-rocm \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --group-add $(getent group render | cut -d: -f3) \
    --ipc=host --shm-size=16g --user $(id -u):$(id -g) \
    -v /home/ahmet/work/mural_rev:/workspace \
    -v /mnt/data:/mnt/data \
    -w /workspace/OpenPCDet-rocm \
    openpcdet-rocm sleep infinity

# 3. set up the shared folder (clones, patches, compiles, installs, verifies)
docker exec openpcdet-rocm bash /opt/openpcdet/bootstrap.sh
```

> ### bootstrap.sh is mandatory after EVERY container creation
>
> This step is **not** optional and **not** one-time-per-machine. `pip install
> -e .` and the spconv-triton install write into the container's
> `site-packages`, not into the bind-mounted shared folder, so they are lost
> whenever the container is removed or recreated (`docker rm`, a change to
> `docker run`, a reboot with `--rm`, ...).
>
> The symptom is an import error at startup:
>
> ```
> ModuleNotFoundError: No module named 'spconv_triton'
> ```
>
> The shared folder keeps the source, the AMD patch, the compiled `.so` ops and
> the Triton cache, so re-running bootstrap is quick — it skips every step that
> is already satisfied. Just run it again:
>
> ```shell
> docker exec openpcdet-rocm bash /opt/openpcdet/bootstrap.sh
> ```
>
> Rule of thumb: **new container ⇒ run bootstrap.sh before training.**

`PYTORCH_ROCM_ARCH` pins the GPU target (find yours with `rocminfo`; an RX 9070
XT is `gfx1201`). Leaving it unset compiles for all visible cards — portable but
slower.

### What the shared folder looks like

```
/home/ahmet/work/mural_rev/        bind-mounted at /workspace
├── OpenPCDet-rocm/                this project
│   ├── .triton-cache/             Triton autotune cache (gitignored)
│   └── pcdet/ops/**/*.so          compiled kernels (gitignored)
└── spconv-triton/                 sparse convolution, patched for AMD
```

Everything lives on the host, so it survives container rebuilds and is shared
between containers. Nothing is written as root: the container runs as uid 1000
throughout, so the files stay owned by you.

### The bootstrap script

`/opt/openpcdet/bootstrap.sh` is baked into the image — deliberately, because it
is needed when the shared folder is *empty* and there is no repository to read a
script from. It:

1. verifies the shared folder is mounted and writable;
2. clones `OpenPCDet-rocm` and `spconv-triton` into it **if missing** (existing
   checkouts are left alone);
3. applies `docker/spconv_triton_amd.patch` to the spconv-triton checkout, once;
4. runs `docker/setup_gpu.sh` from the checkout, which compiles the ops, installs
   `pcdet` in editable mode, verifies the kernels on the GPU, installs the
   patched spconv-triton and warms the Triton cache.

It is idempotent: re-running after a `git pull` skips everything already done.

Override the layout if yours differs:

```shell
docker exec -e SHARED_ROOT=/workspace \
    -e OPENPCDET_DIR=/workspace/OpenPCDet-rocm \
    -e SPCONV_TRITON_DIR=/workspace/spconv-triton \
    openpcdet-rocm bash /opt/openpcdet/bootstrap.sh
```

### Non-root, passwordless sudo

The container runs as the base image's `ubuntu` account (uid/gid 1000), never
root. It has passwordless `sudo`, so package installs work when needed:

```shell
docker exec -it openpcdet-rocm bash
ubuntu@container:/workspace/OpenPCDet-rocm$ sudo apt-get install -y something
```

> **Both group-adds are required when running as `--user`.** On the host
> `/dev/kfd` is owned by `root:render` and `/dev/dri/card0` by `root:video`.
> `--group-add video` alone gets you a device node you cannot open, and
> `torch.cuda.is_available()` silently returns `False`. The image has no `render`
> group, so its gid must be passed numerically as above.

### Why setup is a separate step

`docker build` has no GPU, so the image cannot compile-check or warm anything on
the card. Splitting also means the slow work (ops build, autotune warm-up) runs
once per checkout rather than once per image build.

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

Not in the image: **all source**. The repository and `spconv-triton` live in the
shared folder and are bind-mounted at `/workspace`; `output/` (checkpoints, logs,
tensorboard files) and `.triton-cache/` are written there too. Datasets are
mounted separately (`-v /mnt/data:/mnt/data`).

## Verify the installation

After `bootstrap.sh` (which already runs the first check):

```shell
# GPU ops vs. independent references
python tools/diagnostics/rocm_smoke_test.py

# NumPy voxelizer vs. a reference implementation
python tools/diagnostics/rocm_test_voxelizer.py

# NumPy vs. GPU voxelizer equivalence + microbenchmark
python tools/diagnostics/rocm_test_voxelizer_gpu.py

# Rotated-IoU kernel (self-IoU, overlap cases, timing)
python tools/diagnostics/rocm_test_rotate_iou.py

# KITTI label/calib handling + evaluator on real label files
python tools/diagnostics/rocm_test_kitti_labels.py --root /path/to/kitti
```

All print a table of checks and exit non-zero on a mismatch.

## Training

```shell
cd tools

# data preparation once (writes kitti_infos_*.pkl and gt_database)
python tools/setup/rocm_prepare_kitti.py --data-path /path/to/kitti --workers 8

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

## Committing a container

The repository is bind-mounted, so nothing about the code is in the container and
a bare `docker commit` would capture only the environment. That is usually what
you want: the image stays small and the code stays in git.

To snapshot the *environment* with its compiled ops and warm Triton cache baked
in (useful for moving to another machine), copy them in first:

```shell
docker exec openpcdet-rocm bash -lc '
  rm -rf /opt/snapshot && mkdir -p /opt/snapshot &&
  cp -a /workspace/OpenPCDet/pcdet/ops /opt/snapshot/ &&
  cp -a /workspace/OpenPCDet/.triton-cache /opt/snapshot/ 2>/dev/null || true'

docker commit \
    --message "OpenPCDet ROCm environment: ops built, Triton cache warm" \
    openpcdet-rocm openpcdet-rocm:runnable
```

Note that the compiled ops in such an image were built for the mounted tree's
absolute path, so they are only reusable at the same `WORKDIR`.

