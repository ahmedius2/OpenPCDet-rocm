# OpenPCDet on ROCm (AMD GPUs)
#
# Build:
#   docker build -f docker/rocm.Dockerfile -t openpcdet-rocm .
#
# Run (RDNA3/RDNA4 desktop cards such as the RX 9070 XT are detected as gfx1201):
#   docker run --rm -it \
#       --device=/dev/kfd --device=/dev/dri \
#       --group-add video --ipc=host --shm-size=16g \
#       -v $PWD:/workspace/OpenPCDet -w /workspace/OpenPCDet \
#       openpcdet-rocm
#
# The base image is the official ROCm PyTorch build. `ROCM_PYTORCH_IMAGE` can be
# overridden to track another ROCm/PyTorch release.
ARG ROCM_PYTORCH_IMAGE=rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
FROM ${ROCM_PYTORCH_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Build tooling for the hand-written C++/CUDA (hipified) ops. The base image
# already provides hipcc and the ROCm libraries.
RUN apt-get update -y && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates \
        libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
        libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies (see requirements.txt). `spconv`, `torch_scatter`, `cumm`
# and `av2`/`nuscenes-devkit` are intentionally not needed by the remaining
# models; the repo ships drop-in replacements where relevant.
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt \
    && pip install opencv-python-headless

WORKDIR /workspace/OpenPCDet

# Build the HIPified extensions and install pcdet in editable mode.
#   PYTORCH_ROCM_ARCH pins the GPU target; set it to your card's gfx arch
#   (e.g. gfx1201 for RX 9070 XT). Leaving it unset compiles for all visible
#   cards, which is slower to build but portable.
ARG PYTORCH_ROCM_ARCH=""
RUN if [ -n "$PYTORCH_ROCM_ARCH" ]; then \
        echo "export PYTORCH_ROCM_ARCH=$PYTORCH_ROCM_ARCH" >> /root/.bashrc; \
    fi

COPY . /workspace/OpenPCDet

RUN bash -lc 'python setup.py build_ext --inplace && pip install -e . --no-build-isolation'

# Sanity check: the compiled ops must import and run on the AMD GPU.
RUN bash -lc 'python tools/rocm_smoke_test.py'

CMD ["/bin/bash"]
