# TensorRT Converter for Jetson AGX Xavier
# Simplified version for manual conversion via Python
FROM nvcr.io/nvidia/l4t-tensorrt:r8.5.2-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    git \
    wget \
    libopenblas-base \
    libopenmpi-dev \
    libomp-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip3 install --upgrade pip setuptools wheel

# Install PyTorch for Jetson (JetPack 5.1.x)
RUN pip3 install --no-cache-dir \
    https://developer.download.nvidia.cn/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl

# Install Python packages
RUN pip3 install --no-cache-dir \
    onnx \
    numpy \
    protobuf \
    opencv-python-headless \
    pillow \
    pyyaml \
    tqdm \
    matplotlib \
    scipy \
    requests \
    ultralytics

# Install onnx-simplifier (optional, may fail)
RUN pip3 install --no-cache-dir onnx-simplifier || true

# Create working directories
RUN mkdir -p /models/onnx /models/trt-engines /models/pt

WORKDIR /models

# Default: bash shell
CMD ["/bin/bash"]
