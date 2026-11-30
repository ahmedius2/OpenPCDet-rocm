#!/usr/bin/env bash
#
# One-shot setup for an OpenPCDet-rocm container.
#
# The image ships only the environment (ROCm/PyTorch, toolchain, Python deps,
# unprivileged user) and NOT a copy of this repository - it is bind-mounted at
# run time. Everything that depends on the mounted tree or on the GPU therefore
# happens here:
#
#   1. compile the hipified ops (`setup.py build_ext`) for this checkout
#   2. `pip install -e .` so the mounted tree is importable
#   3. verify the compiled kernels on the GPU
#   4. install the patched spconv-triton that PillarNet needs
#   5. warm the Triton autotune cache
#
# Run this INSIDE the container, from the repository root:
#
#     bash docker/setup_gpu.sh
#
# It is idempotent: re-running skips the expensive steps.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

# spconv-triton needs git; the image installs it, but this script is also meant
# to work in a hand-started container from the bare rocm/pytorch image.
if ! command -v git >/dev/null 2>&1; then
    echo "==> installing git"
    sudo apt-get update -qq && sudo apt-get install -y -qq git ca-certificates >/dev/null
fi

echo "==> compiling the hipified ops for this checkout"
# The image contains no compiled ops (they must be built against the mounted
# tree). Skip if they are already present and newer than the sources.
if ! compgen -G "pcdet/ops/*/*.so" > /dev/null; then
    PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-}" python3 setup.py build_ext --inplace
else
    echo "    already built, skipping (rm the pcdet/ops/*/*.so to force)"
fi

echo "==> installing pcdet in editable mode"
# --no-build-isolation: pip's isolated build env has no torch.
# --config-settings editable_mode=compat: with setuptools >= 64, editable
#   installs go through an overlay build env that shadows the ROCm
#   site-packages, so torch disappears and the build fails with
#   "No module named 'torch'" even with --no-build-isolation.
# Check from OUTSIDE the repo: `import pcdet` succeeds from the repo root purely
# because of cwd, which says nothing about whether the editable install exists.
# This is what makes tools/*.py work when run from tools/.
if (cd /tmp && python3 -c "import pcdet" >/dev/null 2>&1); then
    echo "    already installed, skipping"
else
    pip install -e . --no-build-isolation --no-deps \
        --config-settings editable_mode=compat
fi

echo "==> checking GPU visibility"
python3 - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit(
        'No GPU visible. Run the container with:\n'
        '  --device=/dev/kfd --device=/dev/dri --group-add video\n'
        'Without them torch.cuda cannot initialise.'
    )
print('    device :', torch.cuda.get_device_name(0))
print('    backend:', ('HIP %s' % torch.version.hip) if torch.version.hip else ('CUDA %s' % torch.version.cuda))
PY

echo "==> verifying the compiled ops on the GPU"
python3 tools/diagnostics/rocm_smoke_test.py

echo "==> installing patched spconv-triton (sparse convolution for PillarNet)"
# Installed from the shared-folder checkout that bootstrap.sh creates and
# patches, so the sources live next to the code instead of in a throwaway /tmp
# copy. An existing patched install is reused, so re-running is cheap.
SPCONV_DIR="${SPCONV_TRITON_DIR:-$(cd "$REPO_DIR/.." && pwd)/spconv-triton}"
if python3 -c "
import sys
try:
    import spconv_triton.pytorch._impl.gemm as g
except ImportError:
    sys.exit(1)
sys.exit(0 if 'SPCONV_DW_SAFE' in open(g.__file__).read() else 1)
" 2>/dev/null; then
    echo "    already installed with the AMD patch, skipping"
elif [ -d "$SPCONV_DIR/.git" ]; then
    echo "    installing from $SPCONV_DIR"
    pip install -q hatchling editables
    pip install --no-deps --no-build-isolation -e "$SPCONV_DIR"
else
    echo "    no checkout at $SPCONV_DIR - building a temporary copy"
    bash docker/spconv_triton_install_rocm.sh
fi

echo "==> warming the Triton autotune cache"
# First use of each sparse-conv shape autotunes for minutes; the results persist
# in TRITON_CACHE_DIR and later runs reuse them. Failures here are non-fatal: a
# cold cache only costs time on the first training run.
#
# SPCONV_DW_SAFE is set explicitly rather than inherited: without it the fp32
# weight-gradient autotune list includes three candidates that abort LLVM
# codegen on this backend, which would kill the warmup (and training) outright.
SPCONV_DW_SAFE=1 python3 - <<'PY' || echo "    (warmup skipped - will autotune on first training run)"
import torch
import spconv_triton.pytorch as spconv

dev = 'cuda'
N, H, W = 8000, 496, 432          # small batch: the cache is keyed on channels,
flat = torch.randperm(H * W, device=dev)[:N]   # kernel and dtype, not point count
idx = torch.zeros(N, 3, dtype=torch.int32, device=dev)
idx[:, 1] = (flat // W).int()
idx[:, 2] = (flat % W).int()

for cin in (32, 64, 128, 256):
    f = torch.randn(N, cin, device=dev, requires_grad=True)
    m = spconv.SparseSequential(
        spconv.SubMConv2d(cin, cin, 3, padding=1, bias=False, indice_key='w%d' % cin),
        torch.nn.BatchNorm1d(cin).cuda(), torch.nn.ReLU()).cuda()
    x = spconv.SparseConvTensor(f, idx, spatial_shape=[H, W], batch_size=1)
    m(x).features.sum().backward()
    print('    warmed SubM %d' % cin, flush=True)
PY

echo
echo "Setup complete."
echo
echo "  PointPillar / CenterPoint training:"
echo "      cd tools && python3 train.py --cfg_file cfgs/kitti_models/pointpillar.yaml \\"
echo "          --batch_size 8 --epochs 80 --workers 4 --eval_every 5"
echo
echo "  PillarNet (sparse convolution, fp32):"
echo "      cd tools && SPCONV_DW_SAFE=1 python3 train.py \\"
echo "          --cfg_file cfgs/kitti_models/pillarnet.yaml \\"
echo "          --batch_size 8 --epochs 80 --workers 4 --eval_every 5 --skip_nonfinite_grad"
