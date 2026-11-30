#!/usr/bin/env bash
#
# Build and install spconv-triton with the AMD gfx1201 fixes.
#
# The PyPI wheel cannot be used for fp32 training: three of its weight-gradient
# autotune candidates crash LLVM codegen on this backend, and the wheel has no
# way to skip them. This script clones the upstream source, applies
# docker/spconv_triton_amd.patch, and installs it.
#
# After running, export SPCONV_DW_SAFE=1 to use the safe config list.
#
# Usage:  docker/spconv_triton_install_rocm.sh [install-prefix]
set -euo pipefail

PATCH="$(cd "$(dirname "$0")" && pwd)/spconv_triton_amd.patch"
WORKDIR="${1:-/tmp/spconv-triton-build}"
REPO="https://github.com/L-Reichardt/spconv-triton.git"

if [[ ! -f "$PATCH" ]]; then
    echo "error: patch not found at $PATCH" >&2
    exit 1
fi

# The rocm/pytorch base image ships neither git nor a build backend, and the
# script may be run outside the Dockerfile (e.g. in a hand-started container).
if ! command -v git >/dev/null 2>&1; then
    echo "==> installing git (needed to clone spconv-triton)"
    apt-get update -qq && apt-get install -y -qq git ca-certificates >/dev/null
fi

echo "==> cloning spconv-triton into $WORKDIR"
rm -rf "$WORKDIR"
git clone --depth 1 "$REPO" "$WORKDIR"

echo "==> applying AMD patch"
cd "$WORKDIR"
if git apply --check "$PATCH" 2>/dev/null; then
    git apply "$PATCH"
elif git am --3way "$PATCH" 2>/dev/null; then
    :
else
    echo "error: patch did not apply - upstream may have changed." >&2
    echo "       Inspect docker/spconv_triton_amd.patch and rebase it." >&2
    exit 1
fi

echo "==> installing (--no-deps: torch already provides the ROCm triton)"
pip install -q hatchling editables
pip install --no-deps --no-build-isolation .

echo
echo "Done. Verify with:"
echo "    python3 -c \"import spconv_triton.pytorch._impl.gemm as g; print(len(g._dweight_configs()))\""
echo
echo "Nothing else to do: pcdet/__init__.py sets SPCONV_DW_SAFE automatically,"
echo "so importing pcdet is enough for fp32 sparse convolution to work."
