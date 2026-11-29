# OpenPCDet on ROCm (AMD GPUs)
#
# Build:
#   docker build -f docker/rocm.Dockerfile -t openpcdet-rocm .
#
#   # optional: pin the GPU arch for a faster build (find yours with `rocminfo`)
#   docker build -f docker/rocm.Dockerfile \
#       --build-arg PYTORCH_ROCM_ARCH=gfx1201 -t openpcdet-rocm .
#
# Then, once, in a GPU-enabled container:
#   bash docker/setup_gpu.sh
#
# Run (RDNA3/RDNA4 desktop cards such as the RX 9070 XT report gfx1201):
#   docker run --rm -it \
#       --device=/dev/kfd --device=/dev/dri \
#       --group-add video --ipc=host --shm-size=16g \
#       --user $(id -u):$(id -g) \
#       -v $PWD:/workspace/OpenPCDet -w /workspace/OpenPCDet \
#       openpcdet-rocm
#
# The container runs as the image's unprivileged `ubuntu` account (uid 1000), not
# root. Pass `--user $(id -u):$(id -g)` when bind-mounting so files the container
# writes are owned by you. `--group-add video` is required for /dev/kfd and
# /dev/dri.
#
# WHAT THIS IMAGE DOES *NOT* DO
# -----------------------------
# `docker build` cannot see the GPU, so anything that must execute on the card is
# deliberately left to docker/setup_gpu.sh:
#   * tools/rocm_smoke_test.py (numeric checks of the compiled kernels)
#   * the spconv-triton build (needs no GPU, but its Triton warm-up does)
# Keeping them out means the image builds on any host and the expensive work
# happens once, in a container, rather than being redone per build.
#
# The base image is the official ROCm PyTorch build. `ROCM_PYTORCH_IMAGE` can be
# overridden to track another ROCm/PyTorch release.
ARG ROCM_PYTORCH_IMAGE=rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
FROM ${ROCM_PYTORCH_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Build tooling for the hand-written C++/CUDA (hipified) ops. The base image
# already provides hipcc and the ROCm libraries. `git` is needed by setup.py's
# version stamp and by setup_gpu.sh (to clone spconv-triton).
RUN apt-get update -y && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates sudo \
        libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
        libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# --- unprivileged user -------------------------------------------------------
# The rocm/pytorch image already ships an `ubuntu` account at uid/gid 1000. Reuse
# it rather than creating another user: it already has a home directory, and on
# most hosts the first desktop user is uid 1000, so bind-mounted files end up
# owned by you.
ARG USER_NAME=ubuntu

# `sudo` is installed above so the account can apt-get inside the container.
# /etc/sudoers.d does not exist in the base image.
RUN set -eux; \
    mkdir -p /etc/sudoers.d; \
    echo "${USER_NAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USER_NAME}"; \
    chmod 0440 "/etc/sudoers.d/${USER_NAME}"; \
    # /dev/kfd and /dev/dri are group-owned by video/render on the host.
    for g in video render; do \
        if getent group "$g" >/dev/null; then usermod -aG "$g" "${USER_NAME}"; fi; \
    done; \
    id "${USER_NAME}"

# Python dependencies (see requirements.txt). `spconv`, `torch_scatter`, `cumm`
# and `av2`/`nuscenes-devkit` are intentionally not needed by the remaining
# models; the repo ships drop-in replacements where relevant.
COPY --chown=${USER_NAME} requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && pip install --no-cache-dir opencv-python-headless

USER ${USER_NAME}
WORKDIR /workspace/OpenPCDet

# Make the GPU arch visible to later builds and to interactive shells.
ARG PYTORCH_ROCM_ARCH=""
ENV PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH}
RUN if [ -n "$PYTORCH_ROCM_ARCH" ]; then \
        echo "export PYTORCH_ROCM_ARCH=$PYTORCH_ROCM_ARCH" >> ~/.bashrc; \
    fi

# Stable, user-writable home for the Triton autotune cache. spconv-triton spends
# minutes autotuning each op shape on first use and reuses the results later, so
# mount a volume here to keep them across container restarts.
ENV TRITON_CACHE_DIR=/workspace/.triton-cache
RUN mkdir -p "$TRITON_CACHE_DIR"

# Select the spconv-triton weight-gradient autotune list that compiles on AMD.
# Without it, fp32 sparse convolution aborts in LLVM codegen at C >= 64, which is
# every PillarNet layer. Set here so every container inherits it; see
# docs/SPCONV_TRITON_AMD_PATCH.md.
ENV SPCONV_DW_SAFE=1

COPY --chown=${USER_NAME} . /workspace/OpenPCDet

# Compile the hipified extensions (this also writes pcdet/version.py), then
# install pcdet in editable mode.
#
#   --no-build-isolation is required: pip's isolated build env has no torch.
#   --config-settings editable_mode=compat is ALSO required on this image: with
#   setuptools >= 64, pip builds editable installs through an overlay build env
#   that shadows /usr/local/lib/python3.12/dist-packages, so torch disappears and
#   the build dies with `ModuleNotFoundError: No module named 'torch'` even with
#   --no-build-isolation. compat uses the legacy develop path and avoids it.
#
# No GPU is needed for either step; the compiled ops are only *executed* later,
# by docker/setup_gpu.sh.
RUN python3 setup.py build_ext --inplace \
    && pip install -e . --no-build-isolation --no-deps \
        --config-settings editable_mode=compat

# Everything from here on needs the GPU, so it is intentionally NOT built here.
# Run this once in a GPU-enabled container:
#
#     bash docker/setup_gpu.sh
#
# It verifies the kernels (tools/rocm_smoke_test.py), installs the patched
# spconv-triton needed by PillarNet, and warms the Triton autotune cache.

CMD ["/bin/bash"]
