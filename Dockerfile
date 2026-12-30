# Dockerfile for SO-101 Bench (Isaac Sim 5.1 + Isaac Lab 2.3 + SO-101 Bench)
#
# Build (from the repository root):
#   docker build -t so101-bench:latest .
#
# Run (requires an NVIDIA GPU and the NVIDIA Container Toolkit):
#   docker run --rm -it --gpus all --network=host so101-bench:latest
#
# The image is based on NVIDIA's Isaac Sim 5.1 container, which ships Python 3.11
# and all Isaac Sim / Omniverse / CUDA dependencies. Isaac Lab 2.3 and this
# repository are installed on top of it, together with the evaluation
# dependencies and the ~2 GB SO-101 Bench USD assets.

FROM nvcr.io/nvidia/isaac-sim:5.1.0

USER root

# Isaac Sim / Omniverse environment
ENV HOME=/root \
    ACCEPT_EULA=Y \
    OMNI_KIT_ACCEPT_EULA=YES \
    ISAACLAB_PATH=/workspace/IsaacLab \
    SO101_BENCH_ROOT=/workspace/so101_bench \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all

ARG ISAACLAB_VERSION=v2.3.2
ARG ISAACLAB_REPO=https://github.com/isaac-sim/IsaacLab.git

# System tools needed for cloning / building / diagnostics
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        curl \
        ca-certificates \
        build-essential \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Isaac Lab 2.3 (bundled extensions: isaaclab, assets, tasks, rl, mimic).
# The NGC Isaac Sim image ships Isaac Sim in /isaac-sim; Isaac Lab expects it
# at _isaac_sim/python.sh, so link it before running the installer.
RUN git clone --depth 1 --branch "${ISAACLAB_VERSION}" "${ISAACLAB_REPO}" "${ISAACLAB_PATH}" \
    && ln -sfn /isaac-sim "${ISAACLAB_PATH}/_isaac_sim" \
    && cd "${ISAACLAB_PATH}" \
    && ./isaaclab.sh --install

# Copy SO-101 Bench into the image and install the extension editable
COPY . "${SO101_BENCH_ROOT}"

RUN cd "${SO101_BENCH_ROOT}" \
    && "${ISAACLAB_PATH}/isaaclab.sh" -p -m pip install -e source/so101_bench

# Python dependencies used by the evaluation scripts, policy servers and
# environment utilities (on top of what Isaac Sim / Isaac Lab already provide)
RUN "${ISAACLAB_PATH}/isaaclab.sh" -p -m pip install \
        "psutil" \
        "msgpack" \
        "pyzmq" \
        "tqdm" \
        "pillow" \
        "scipy" \
        "opencv-python-headless" \
        "imageio" \
        "imageio-ffmpeg" \
        "pyarrow" \
        "fastapi" \
        "uvicorn" \
        "httpx" \
        "requests"

# Download the ~2 GB public USD asset bundle into
# source/so101_bench/so101_bench/assets/usd/
RUN cd "${SO101_BENCH_ROOT}" \
    && "${ISAACLAB_PATH}/isaaclab.sh" -p scripts/download_assets.py \
    && touch "${SO101_BENCH_ROOT}/source/so101_bench/so101_bench/assets/usd/.so101_bench_assets_public_v2"

# Keep the README's ~/IsaacLab path working
RUN ln -sfn "${ISAACLAB_PATH}" /root/IsaacLab

WORKDIR "${SO101_BENCH_ROOT}"

# Headless evaluation entrypoint; override with another command, e.g.
#   docker run ... so101-bench:latest bash
CMD ["bash"]
