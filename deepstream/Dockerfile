# DeepStream + AI Consumer Dockerfile (Optimized)
# For JetPack 5.1.3 (Jetson AGX Xavier)
# =====================================
#
# Build: docker-compose build deepstream
# Run:   docker-compose up -d

# ============================================
# Stage 1: Dependencies
# ============================================
# Using samples image (lighter than triton, excludes Triton Inference Server)
# Compatible with JetPack 5.1.2 (L4T 35.4.1)
FROM nvcr.io/nvidia/deepstream:6.3-triton-multiarch AS base

# Environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CUDA_VER=11.4 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# System dependencies (single layer, cleaned up)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    python3-gi \
    python3-gst-1.0 \
    gir1.2-gst-rtsp-server-1.0 \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libopencv-dev \
    # Additional utilities for debugging
    curl \
    vim-tiny \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# ============================================
# Stage 2: Python Dependencies (cached layer)
# ============================================
FROM base AS python-deps

# Upgrade pip
RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

# Copy requirements first for better caching
COPY deepstream/requirements.txt /tmp/ds_requirements.txt
COPY requirements.txt /tmp/app_requirements.txt

# Install Python packages
RUN pip3 install --no-cache-dir -r /tmp/ds_requirements.txt \
    && pip3 install --no-cache-dir -r /tmp/app_requirements.txt || true

# Install DeepStream Python bindings (pyds)
RUN pip3 install --no-cache-dir pyds-ext

# Fix: onnxruntime 1.19+ crashes on Jetson Orin NX (thread affinity bug)
# Downgrade to 1.17.1 which is stable on both Xavier and Orin
RUN pip3 install --no-cache-dir --force-reinstall onnxruntime==1.17.1

# ============================================
# Stage 3: Application
# ============================================
FROM python-deps AS app

WORKDIR /app

# Copy application code
COPY . /app/

# Create models directory structure
RUN mkdir -p /app/models/onnx /app/models/trt-engines

# Create cache directory for TensorRT engines
RUN mkdir -p /root/.cache/trt-engines

# Health check script
RUN echo '#!/bin/bash\npython3 -c "import redis; r=redis.Redis(host=\"${REDIS_HOST:-localhost}\"); r.ping()"' > /healthcheck.sh \
    && chmod +x /healthcheck.sh

# ============================================
# NOTES:
# - Custom parser (libnvdsinfer_custom_impl_Yolo.so) must be built on Jetson host
#   and mounted into container via docker-compose volumes.
# - See STARTUP_GUIDE.md for build instructions.
# - TensorRT engines are platform-specific and should be built on target device.
# ============================================

# Default command (override in docker-compose)
CMD ["python3", "/app/deepstream/stream_manager_nvinfer.py"]
