#!/usr/bin/env bash
#
# Container bootstrap: make the shared folder a working OpenPCDet-rocm checkout.
#
# The container bind-mounts a SHARED folder (default /workspace) that holds all
# the source checkouts. This script makes sure the required ones are present -
# cloning any that are missing - then delegates to the repository's own setup.
#
#   /workspace/                      <- shared folder (bind mount)
#   ├── OpenPCDet-rocm/              <- this project
#   ├── spconv-triton/               <- sparse conv, patched for AMD
#   └── ...                          <- anything else you keep there
#
# and /mnt/data is mounted separately for datasets.
#
# Runs as the unprivileged `ubuntu` user, so anything it writes into the shared
# folder is owned by the host user, never by root.
#
# Usage, from inside the container:
#
#     bash /opt/openpcdet/bootstrap.sh
#
# Environment overrides:
#     SHARED_ROOT        default /workspace
#     OPENPCDET_DIR      default $SHARED_ROOT/OpenPCDet-rocm
#     SPCONV_TRITON_DIR  default $SHARED_ROOT/spconv-triton
#     OPENPCDET_REPO     git URL used when the checkout is missing
#     SPCONV_TRITON_REPO git URL used when the checkout is missing
#
# Idempotent: re-running does nothing expensive if everything is already set up.
set -euo pipefail

SHARED_ROOT="${SHARED_ROOT:-/workspace}"
OPENPCDET_DIR="${OPENPCDET_DIR:-$SHARED_ROOT/OpenPCDet-rocm}"
SPCONV_TRITON_DIR="${SPCONV_TRITON_DIR:-$SHARED_ROOT/spconv-triton}"
OPENPCDET_REPO="${OPENPCDET_REPO:-https://github.com/ahmedius2/OpenPCDet-rocm.git}"
SPCONV_TRITON_REPO="${SPCONV_TRITON_REPO:-https://github.com/L-Reichardt/spconv-triton.git}"

if [[ "$(id -u)" == "0" ]]; then
    echo "error: run as the unprivileged user, not root - files created in the" >&2
    echo "       shared folder would be owned by root on the host." >&2
    exit 1
fi

echo "==> shared folder: $SHARED_ROOT"
if [[ ! -d "$SHARED_ROOT" ]]; then
    echo "error: $SHARED_ROOT does not exist. Bind-mount it:" >&2
    echo "  -v /path/to/shared:/workspace" >&2
    exit 1
fi
if [[ ! -w "$SHARED_ROOT" ]]; then
    echo "error: $SHARED_ROOT is not writable by $(id -un)." >&2
    echo "       Cloning would fail. Check the mount's ownership." >&2
    exit 1
fi

clone_if_missing() {
    local dir="$1" url="$2" name="$3"
    if [[ -d "$dir/.git" ]]; then
        echo "    $name: present"
        return 0
    fi
    if [[ -e "$dir" ]]; then
        echo "error: $dir exists but is not a git checkout." >&2
        echo "       Move it aside, or set ${4} to point elsewhere." >&2
        exit 1
    fi
    echo "    $name: cloning $url"
    git clone "$url" "$dir"
}

echo "==> source checkouts"
clone_if_missing "$OPENPCDET_DIR" "$OPENPCDET_REPO" "OpenPCDet-rocm" OPENPCDET_DIR
clone_if_missing "$SPCONV_TRITON_DIR" "$SPCONV_TRITON_REPO" "spconv-triton" SPCONV_TRITON_DIR

# spconv-triton must carry the AMD fix before it is installed. The patch lives in
# the OpenPCDet checkout so there is a single copy of it.
PATCH="$OPENPCDET_DIR/docker/spconv_triton_amd.patch"
if [[ -f "$PATCH" ]]; then
    if grep -q SPCONV_DW_SAFE "$SPCONV_TRITON_DIR/spconv_triton/pytorch/_impl/gemm.py" 2>/dev/null; then
        echo "    spconv-triton: AMD patch already applied"
    else
        echo "    spconv-triton: applying AMD patch"
        if ! git -C "$SPCONV_TRITON_DIR" apply --check "$PATCH" 2>/dev/null; then
            echo "error: patch does not apply to $SPCONV_TRITON_DIR (upstream changed?)." >&2
            echo "       Inspect $PATCH" >&2
            exit 1
        fi
        git -C "$SPCONV_TRITON_DIR" apply "$PATCH"
    fi
else
    echo "warning: $PATCH not found; spconv-triton will be installed unpatched" >&2
fi

echo "==> running the repository setup"
cd "$OPENPCDET_DIR"
# setup_gpu.sh does the GPU-dependent work (compile ops, install, verify, warm).
# It reads SPCONV_TRITON_DIR so it installs the checkout prepared above rather
# than cloning a throwaway copy.
SPCONV_TRITON_DIR="$SPCONV_TRITON_DIR" bash docker/setup_gpu.sh
