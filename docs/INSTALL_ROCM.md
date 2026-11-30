# Installation on AMD GPUs (ROCm)

This fork runs OpenPCDet on AMD GPUs. It was developed and validated on an
**RX 9070 XT (gfx1201, ROCm 7.x / PyTorch 2.14)** using the official
`rocm/pytorch` container, but any ROCm-supported AMD card should work.

Two things make the original code NVIDIA-only, and both are addressed here:

1. **Hand-written CUDA kernels.** The ops under `pcdet/ops` are compiled with
   `hipcc` instead. PyTorch hipifies `CUDAExtension` sources automatically on
   ROCm, and `setup.py` handles the one file naming collision (see below).
2. **spconv / torch_scatter / numba.cuda.** None of them support ROCm, so the
   models that need them were removed and the remaining code paths were
   reimplemented without them.

---

## Requirements

* Ubuntu 22.04 / 24.04, an AMD GPU supported by ROCm
* `rocm/pytorch` container (recommended) or a matching ROCm + PyTorch install
* Python 3.10+

## Recommended: Docker

```shell
docker build -f docker/rocm.Dockerfile -t openpcdet-rocm \
    --build-arg PYTORCH_ROCM_ARCH=gfx1201 .

docker run --rm -it \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --ipc=host --shm-size=16g \
    -v $PWD:/workspace/OpenPCDet -w /workspace/OpenPCDet \
    openpcdet-rocm
```

Use `rocm-smi` (or `rocminfo`) on the host to find your GPU's `gfx` target if it
is not `gfx1201`. You can also leave `PYTORCH_ROCM_ARCH` unset; the build is then
portable but slower.

## Manual install

Inside the `rocm/pytorch` image (or an equivalent environment):

```shell
apt-get update && apt-get install -y build-essential git

# Python dependencies. spconv / torch_scatter are NOT required.
pip install -r requirements.txt

# 1. Compile the hipified ops FIRST (this is required — the repo ships only
#    CUDA sources, so pcdet.ops.* will not import until these .so files exist).
#    PYTORCH_ROCM_ARCH speeds the build up by targeting a single GPU.
PYTORCH_ROCM_ARCH=gfx1201 python3 setup.py build_ext --inplace

# 2. Then install pcdet in editable mode. TWO flags are required:
#      --no-build-isolation          pip's isolated env has no torch
#      --config-settings editable_mode=compat
#    The second one is easy to miss. With setuptools >= 64, pip builds editable
#    installs through an overlay build environment that shadows
#    /usr/local/lib/python3.12/dist-packages. torch then becomes invisible and
#    the build fails with "ModuleNotFoundError: No module named 'torch'" even
#    with --no-build-isolation. compat mode uses the legacy develop path.
pip install -e . --no-build-isolation --no-deps \
    --config-settings editable_mode=compat

# 3. PillarNet only: sparse convolution. Installs a patched spconv-triton.
docker/spconv_triton_install_rocm.sh
```

No environment variable needs to be set by hand: `pcdet/__init__.py` sets
`SPCONV_DW_SAFE=1` on import, which is what makes fp32 sparse convolution work.
(`setdefault`, so an explicit value still wins.)

> **The ops must be built before anything else works.** A fresh clone only
> contains `*.cu` / `*.cpp` sources; `pcdet/ops/iou3d_nms` etc. import the
> compiled `.so` files, so `import pcdet.models` fails until step 1 has run.
> Re-run it whenever you change anything under `pcdet/ops/`.
>
> The build artefacts (`build/`, `*.so`, the hipified `*.hip` files) are
> gitignored, so they never show up as repo changes.

Verify the build worked:

```shell
python tools/diagnostics/rocm_smoke_test.py
```

## Voxelization: NumPy or GPU

The point → voxel transform that spconv used to provide has two implementations
with bit-identical output (`pcdet/datasets/processor/voxel_generator*.py`):

| | where it runs | when to use |
|---|---|---|
| `VoxelGenerator` (NumPy) | inside DataLoader workers, one core each | **default**; best end-to-end throughput |
| `TorchVoxelGenerator` (torch) | on the GPU | only with `--workers 0`, or if points already live on the GPU |

**The NumPy path is the default and is what you want for training.** The GPU
path is opt-in; leaving `VOXEL_GENERATOR_DEVICE` unset (or `cpu`) selects NumPy.
Using `cuda` together with `--workers > 0` now raises a clear error instead of
the cryptic `Cannot re-initialize CUDA in forked subprocess` failure.

Select it per data-processor entry:

```yaml
    - NAME: transform_points_to_voxels
      VOXEL_SIZE: [0.16, 0.16, 4]
      MAX_POINTS_PER_VOXEL: 32
      MAX_NUMBER_OF_VOXELS: {'train': 16000, 'test': 40000}
      # VOXEL_GENERATOR_DEVICE: cuda     # opt in; omit for the NumPy path
```

### Is the GPU faster? Only in one specific case

Per-call, on a 120k-point scan, the GPU wins clearly:

| voxel size | NumPy | GPU |
|---|---|---|
| 0.16 m (PointPillar) | 21.2 ms | **7.9 ms** |
| 0.05 m (fine voxels) | 19.2 ms | **1.9 ms** |
| 5k points | **0.2 ms** | 0.9 ms (launch overhead) |

But that is not how the data pipeline uses it. End-to-end batch throughput
(batch 4, real-density scans):

| config | ms/batch | frames/s |
|---|---|---|
| NumPy, `--workers 0` | 70 | 57 |
| GPU, `--workers 0` | **52** | **77** |
| NumPy, `--workers 2` | 35 | 114 |
| NumPy, `--workers 4` | 24 | **165** |
| GPU, `--workers >0` | — | **fails** |

Two reasons the NumPy path wins overall:

1. The DataLoader runs the transform in **worker processes**, so `--workers N`
   scales it across N cores. The GPU is a single shared device and gains nothing
   from more workers.
2. `torch`/CUDA cannot be re-initialized in a **forked** worker
   (`Cannot re-initialize CUDA in forked subprocess`), so the GPU path only works
   with `--workers 0` — which is slower than NumPy with workers.

So the GPU voxelizer is worth enabling only when you run single-process
(`--workers 0`), which is itself the slowest configuration. It is kept because
it is bit-exact, and it becomes attractive if you ever feed points that are
already on the GPU, or if the loader is switched to the `spawn` start method.

Verify the two implementations agree on your machine:

```shell
python tools/diagnostics/rocm_test_voxelizer_gpu.py     # equivalence + microbenchmark
python tools/scripts/rocm_bench_voxelizer_e2e.py    # end-to-end throughput
```

## Verifying the installation

```shell
# GPU kernels vs. independent references (iou3d, roiaware, pointnet2, scatter)
python tools/diagnostics/rocm_smoke_test.py

# The NumPy voxelizer vs. a straightforward reference implementation
python tools/diagnostics/rocm_test_voxelizer.py

# KITTI label/calib handling + the evaluator, using real label files
python tools/diagnostics/rocm_test_kitti_labels.py --root /path/to/kitti
```

All three print a table of checks and exit non-zero on a mismatch.

## Preparing and running on real KITTI

```shell
# 1. Lay out the data as KITTI expects:
#    <root>/training/{velodyne,label_2,calib,image_2}
#    <root>/ImageSets/{train,val,test}.txt
#    <root>/testing/{velodyne,calib,image_2}      (test split)
#    <root>/training/planes/*.txt                 (road planes, for USE_ROAD_PLANE)

# 2. Build the info pickles + gt_database (takes a few minutes for 7481 frames)
cd tools
python tools/setup/rocm_prepare_kitti.py --data-path /mnt/data/kitti --workers 8

# 3. Train / test. Point the config's DATA_CONFIG.DATA_PATH at your dataset;
#    the shipped kitti configs expect `../data/kitti` relative to tools/.
python train.py --cfg_file cfgs/kitti_models/pointpillar.yaml \
       --batch_size 4 --epochs 80 --workers 4 --eval_every 5
```

Validate the extracted dataset before training (file sizes, point ranges,
intensity, label/calib parsing):

```shell
python tools/diagnostics/rocm_check_kitti_data.py --root /mnt/data/kitti
```

## Running

`tools/train.py`, `tools/test.py` and `tools/demo.py` work unchanged:

```shell
cd tools
python train.py   --cfg_file cfgs/kitti_models/pointpillar.yaml --batch_size 4 --epochs 80
python test.py    --cfg_file cfgs/kitti_models/pointpillar.yaml --batch_size 4 \
                  --ckpt ../output/.../checkpoint_epoch_80.pth
```

For long runs, cap the per-process thread pools in the environment (see
`tools/setup/run_with_threads.py`) and use `tools/scripts/stop_training.py` / `tools/scripts/resume_training.py` to
manage a background run — both are described in the main [README](../README.md).

`tools/diagnostics/rocm_infer_test.py` runs the `tools/demo.py` inference path headless
(without open3d/mayavi).

---

## Supported models

The models that remain run on plain dense convolutions and need no spconv:

| Model | Configs |
|-------|---------|
| PointPillar | `kitti_models/pointpillar*.yaml`, `nuscenes_models/cbgs_pp_multihead.yaml`, `once_models/pointpillar.yaml`, `waymo_models/pointpillar_1x.yaml` |
| CenterPoint (pillar VFE) | `nuscenes_models/cbgs_dyn_pp_centerpoint.yaml`, `waymo_models/centerpoint_pillar_1x.yaml`, `waymo_models/centerpoint_dyn_pillar_1x.yaml` |
| PillarNet | `kitti_models/pillarnet.yaml` (needs `spconv-triton`, see below) |

All other models were **removed**, because they depend on spconv
(SECOND, PV-RCNN, PV-RCNN++, Voxel R-CNN, CenterPoint-voxel, PartA2, VoxelNeXt,
DSVT, Focals Conv) or on point clouds encoded by pointnet2 (PointRCNN, CaDDN,
MPPNet, and the multimodal TransFusion/BEVFusion detectors). PillarNet is kept
because its backbone is 2D sparse, which spconv-triton handles on ROCm.

## What was changed

| Area | Change |
|------|--------|
| `setup.py` | Detects ROCm via `torch.utils.cpp_extension.IS_HIP_EXTENSION`; hipifies + compiles the ops for the local GPU arch; `bev_pool_cuda.cu` renamed to `bev_pool_kernel.cu` so PyTorch's hipify does not emit two objects with the same name. |
| `pcdet/ops` | `iou3d_nms` and `roiaware_pool3d` remain and are hipified. Ops only used by removed models (`bev_pool`, `ingroup_inds`, `roipoint_pool3d`, `pointnet2_batch`, `pointnet2_stack`) were removed. |
| Voxelization | `pcdet/datasets/processor/voxel_generator.py` replaces `spconv.utils.VoxelGenerator` with a pure NumPy implementation that emits the same `voxels` / `coordinates` / `num_points_per_voxel` layout. |
| `torch_scatter` | `pcdet/utils/scatter_utils.py` provides `scatter_mean` / `scatter_max` with plain PyTorch ops (used by the dynamic VFE modules), and uses the real package when installed. |
| `numba.cuda` | The KITTI/ONCE evaluators' rotated-IoU kernel crashes on ROCm. `pcdet/utils/rotate_iou_numpy.py` provides a NumPy implementation that is used automatically when `numba.cuda` is unavailable. |
| Checkpointing | `torch.load` now passes `weights_only=False`, required for the checkpoints this project writes under PyTorch >= 2.6. |
| NumPy 2.x | Removed uses of the aliases `np.int` / `np.float` / `np.bool`, which are gone in NumPy >= 1.24. |
| AMP | Uses the non-deprecated `torch.amp.*` API so it works on torch 2.14. |

## Notes and limitations

### PillarNet and sparse convolution on ROCm

PillarNet is the one model here that needs sparse convolution. `spconv` has no
ROCm support, but [spconv-triton](https://github.com/L-Reichardt/spconv-triton)
reimplements the same API in Triton and runs on AMD GPUs.

**Install it from patched source, not from PyPI.** The wheel works for inference
and bf16 training, but it cannot run fp32 sparse convolution — three of its
weight-gradient autotune candidates abort the process in LLVM codegen (see
below). The repo ships a script that applies the fix:

```shell
# From the repository root. Needs network access; installs git if missing.
docker/spconv_triton_install_rocm.sh
```

You do **not** need to export `SPCONV_DW_SAFE` yourself: `import pcdet` sets it
(see `pcdet/__init__.py`), so training, evaluation and inference are covered.

The `rocm.Dockerfile` runs the same script and exports `SPCONV_DW_SAFE=1`, so an
image built from it needs no extra steps. If you are not using the Dockerfile,
you must run both commands above yourself — `pip install spconv-triton` alone is
not enough for PillarNet.

`pip install --no-deps spconv-triton` (the wheel) remains fine if you only want
PillarNet **inference**, or training with `--amp_dtype bf16`.

PillarNet's 3D backbone is a *2D* sparse stack — pillars are one cell tall — so
the cost is nothing like the 3D CONV path used by SECOND-style models. Measured
on an RX 9070 XT (gfx1201), 30k pillars on a 496x432 grid, per forward+backward:

| op | steady state | first use (autotune) |
|---|---|---|
| `SubMConv2d 32->32 k3` | 1 ms | ~505 s |
| `SparseConv2d 32->64 k3s2` | 2 ms | ~462 s |

**The first use of each config is the expensive part.** Triton autotunes the
kernels once and stores the winning config on disk; every later process reuses
it (a warm rerun of the same config took 0.77 s instead of 54 s). So:

> Keep `TRITON_CACHE_DIR` at a stable path (default `~/.triton/cache`) and do
> not wipe it between runs. A cold cache costs several minutes of one-time
> autotuning per distinct op shape before epoch 1 starts.

The autotune cache key is the op *configuration* (channels, kernel, dtype, 2D vs
3D), not the point count, so warming it with a small batch covers training at
any batch size.

#### fp32 crashes the AMD backend on some autotune candidates

In pure fp32, sparse convolution aborts the process at `C >= 64`:

```
LiveIntervalUnion.cpp:68: extract(const LiveInterval &, const LiveRange &):
Assertion `SegPos.value() == &VirtReg && "Inconsistent LiveInterval"' failed.
```

This is not a problem with the kernel; it is three specific weight-gradient
autotune candidates whose register pressure/pipelining breaks LLVM's register
allocator on gfx1201:

| `BLOCK_P, BLOCK_K, BLOCK_C, warps, stages` |
|---|
| `256, 64, 64, 8, 3` |
| `128, 32, 32, 4, 6` |
| `128, 128, 64, 8, 3` |

Every other candidate compiles, and `C=32` never triggers it, which is why the
crash looked channel-dependent. Run with the safe list instead:

```shell
python3 ... train.py ...
```

With that set, **fp32 works at every PillarNet channel width** (32/64/128/256)
and the model trains in pure fp32 — no autocast, no bf16, no NaN issues. That is
the recommended way to train PillarNet here; bf16 also works but is an
unnecessary numerical compromise once fp32 is available.

**Do not install spconv-triton from PyPI for training.** The wheel has no
`SPCONV_DW_SAFE` support, so the variable is silently ignored and the safe
config list is never used. Worse, the crash is *intermittent*: autocasting only
downcasts some ops, so on a given cold cache the same fp32 layer at C=64 passed
on two runs and aborted on a third. The result is a latent, non-deterministic
SIGABRT rather than a reproducible failure — easy to mistake for something else.

Use `docker/spconv_triton_install_rocm.sh`, which builds the patched source. See
`docs/SPCONV_TRITON_AMD_PATCH.md`.

* Training with mixed precision (`--use_amp`) and distributed training (`nccl`)
  both work on ROCm. Single-GPU training is the tested path.
* `tools/demo.py` still needs a visualisation backend (`open3d` or `mayavi`).
  `tools/diagnostics/rocm_infer_test.py` runs the same inference headless if you just want
  predictions.
* Optional datasets (`nuscenes`, `waymo`, `lyft`, `argo2`) are imported lazily, so
  a missing dataset SDK no longer prevents the other datasets from working.
