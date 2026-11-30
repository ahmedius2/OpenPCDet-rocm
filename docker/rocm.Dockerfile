# OpenPCDet on ROCm (AMD GPUs)
#
# The image is the ENVIRONMENT only - ROCm/PyTorch, the build toolchain, Python
# dependencies and a bootstrap script. It contains no source code.
#
# All source lives in a SHARED FOLDER on the host, bind-mounted into the
# container. That folder holds every checkout the project needs, so the code,
# the compiled ops and the Triton cache all persist outside the container:
#
#   /path/to/shared/                 bind-mounted at /workspace
#   ├── OpenPCDet-rocm/              this project
#   └── spconv-triton/               sparse conv, patched for AMD
#
# and datasets are mounted separately (e.g. -v /mnt/data:/mnt/data).
#
# Build:
#   docker build -f docker/rocm.Dockerfile -t openpcdet-rocm .
#
# Run:
#   docker run -d --name openpcdet-rocm \
#       --device=/dev/kfd --device=/dev/dri \
#       --group-add video --group-add $(getent group render | cut -d: -f3) \
#       --ipc=host --shm-size=16g --user $(id -u):$(id -g) \
#       -v /home/ahmet/work/mural_rev:/workspace \
#       -v /mnt/data:/mnt/data \
#       -w /workspace/OpenPCDet-rocm \
#       openpcdet-rocm sleep infinity
#
# Setup, once per checkout (clones missing repos, patches, compiles, installs):
#   docker exec openpcdet-rocm bash /opt/openpcdet/bootstrap.sh
#
# The container runs as the unprivileged `ubuntu` user (uid 1000) throughout, so
# everything it writes into the shared folder is owned by the host user. Pass
# `--user $(id -u):$(id -g)` if your uid differs from 1000.
ARG ROCM_PYTORCH_IMAGE=rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
FROM ${ROCM_PYTORCH_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Build tooling for the hand-written C++/CUDA (hipified) ops; the base image
# already provides hipcc and the ROCm libraries. `git` is needed to clone missing
# checkouts and by setup.py's version stamp.
RUN apt-get update -y && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates sudo \
        libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
        libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# --- unprivileged user -------------------------------------------------------
# Reuse the `ubuntu` account (uid/gid 1000) that the base image already ships
# rather than adding another. On most hosts the first desktop user is uid 1000,
# so bind-mounted files come back owned by you.
ARG USER_NAME=ubuntu

# /etc/sudoers.d does not exist in the base image. sudo lets the account apt-get
# inside the container without running the container itself as root.
RUN set -eux; \
    mkdir -p /etc/sudoers.d; \
    echo "${USER_NAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USER_NAME}"; \
    chmod 0440 "/etc/sudoers.d/${USER_NAME}"; \
    # /dev/kfd and /dev/dri are group-owned by video/render on the host. Both are
    # required: with --user, `--group-add video` alone yields a device node the
    # process cannot open, and torch.cuda.is_available() silently returns False.
    for g in video render; do \
        if getent group "$g" >/dev/null; then usermod -aG "$g" "${USER_NAME}"; fi; \
    done; \
    id "${USER_NAME}"

# Python dependencies. `spconv`, `torch_scatter`, `cumm` and
# `av2`/`nuscenes-devkit` are intentionally absent; the repo ships drop-in
# replacements where relevant.
COPY --chown=${USER_NAME} requirements.txt /opt/openpcdet/requirements.txt
RUN pip install --no-cache-dir -r /opt/openpcdet/requirements.txt \
    && pip install --no-cache-dir opencv-python-headless

# The bootstrap script is the only project file in the image. It exists so a
# fresh shared folder (or an empty one) can be brought up from inside the
# container: it clones OpenPCDet-rocm and spconv-triton if missing, patches
# spconv-triton, then runs the repository's own setup.
#
# It cannot live in the repo, because it is needed when the repo is absent.
COPY --chown=${USER_NAME} --chmod=0755 docker/bootstrap.sh /opt/openpcdet/bootstrap.sh

USER ${USER_NAME}

# Mount points, created as root because /workspace is root-owned in the base
# image, then handed to the user so a plain `docker run` without the mounts
# still behaves. With the mounts the contents and ownership come from the host.
USER root
RUN mkdir -p /workspace /mnt/data && \
    chown ${USER_NAME}:${USER_NAME} /workspace /mnt/data
USER ${USER_NAME}

WORKDIR /workspace/OpenPCDet-rocm

ARG PYTORCH_ROCM_ARCH=""
ENV PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH}
RUN if [ -n "$PYTORCH_ROCM_ARCH" ]; then \
        echo "export PYTORCH_ROCM_ARCH=$PYTORCH_ROCM_ARCH" >> ~/.bashrc; \
    fi

# Locations inside the shared folder. Override at run time if your layout
# differs; /opt/openpcdet/bootstrap.sh names its variables in its header.
ENV SHARED_ROOT=/workspace \
    OPENPCDET_DIR=/workspace/OpenPCDet-rocm \
    SPCONV_TRITON_DIR=/workspace/spconv-triton

# Triton autotune cache, inside the shared folder so it persists across
# containers and is shared between them. First use of each sparse-conv op shape
# autotunes for minutes; later runs reuse the result. `.triton-cache/` is
# gitignored in OpenPCDet-rocm, so it is never committed.
ENV TRITON_CACHE_DIR=/workspace/OpenPCDet-rocm/.triton-cache

# Selects the spconv-triton weight-gradient autotune list that compiles on AMD.
# Without it, fp32 sparse convolution aborts in LLVM codegen at C >= 64, which is
# every PillarNet layer. See docs/SPCONV_TRITON_AMD_PATCH.md.
ENV SPCONV_DW_SAFE=1

# Sanity check that the environment is sound; needs no repository.
RUN python3 -c "import torch, numpy, yaml, easydict, cv2; print('torch', torch.__version__)"

# Everything requiring source or a GPU is done by the bootstrap script, once per
# checkout:
#
#     docker exec openpcdet-rocm bash /opt/openpcdet/bootstrap.sh
#
CMD ["/bin/bash"]
