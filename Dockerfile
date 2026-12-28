# AnchorD (IROS 2026): evaluation on the authors' SprayD data set, Table II of the paper.
#
# Build (about 7 GB of downloads):
#   docker build -t anchord:demo .
# Fetch SprayD (0.6 GB) and the two Depth Anything 3 weight files (2 x 1.3 GB, Apache-2.0):
#   mkdir -p data && docker/fetch_data.sh data
# Run (NVIDIA GPU needed; results in data/results):
#   docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/data:/data" anchord:demo
# Options: -e METHODS="anchord global_affine" -e LIMIT=9 (first 9 frames only; a subset is shown but not judged)
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 libgomp1 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PIP_RETRIES=10 PIP_RESUME_RETRIES=20 PIP_DEFAULT_TIMEOUT=60
RUN pip install "pip==25.3"
# CUDA libraries at the versions that torch 2.8.0+cu126 asks for; JAX uses the same ones. The order of the README
# (JAX first, then torch) ends with the same versions, but downloads several libraries twice.
RUN pip install nvidia-cublas-cu12==12.6.4.1 nvidia-cuda-nvrtc-cu12==12.6.77
RUN pip install nvidia-cudnn-cu12==9.10.2.21
RUN pip install nvidia-nvjitlink-cu12==12.6.85 nvidia-cusparse-cu12==12.5.4.2 \
    nvidia-cusolver-cu12==11.7.1.2 nvidia-cufft-cu12==11.3.0.4 nvidia-nccl-cu12==2.27.3
RUN pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
RUN pip install "numpy==1.26.4" "jax[cuda12]==0.7.1"

WORKDIR /anchord
COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY src ./src
RUN MAKEFLAGS=-j2 pip install -e ".[rgb,research]"
COPY . .

RUN useradd --create-home demo && mkdir -p /data && chown demo /data
ENV PYTHONPATH=/anchord PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false \
    HF_HOME=/data/huggingface HF_HUB_OFFLINE=1 MPLCONFIGDIR=/data/.cache/matplotlib XDG_CACHE_HOME=/data/.cache \
    DATA_DIR=/data
USER demo
CMD ["bash", "docker/run_demo.sh"]
