# DeepStream + AI Consumer Dockerfile
# For JetPack 5.1.3 (Jetson AGX Xavier)
# =====================================

FROM nvcr.io/nvidia/deepstream-l4t:6.3-samples

# Environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CUDA_VER=11.4

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    python3-gi \
    python3-gst-1.0 \
    gir1.2-gst-rtsp-server-1.0 \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libopencv-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip3 install --upgrade pip setuptools wheel

# Build DeepStream-Yolo custom parser
# Need to set proper include paths for TensorRT
RUN git clone https://github.com/marcoslucianops/DeepStream-Yolo.git /tmp/DeepStream-Yolo && \
    cd /tmp/DeepStream-Yolo && \
    export CPLUS_INCLUDE_PATH=/usr/include/aarch64-linux-gnu:/usr/local/cuda-11.4/include:$CPLUS_INCLUDE_PATH && \
    CUDA_VER=11.4 make -C nvdsinfer_custom_impl_Yolo && \
    mkdir -p /app/deepstream/nvinfer/nvdsinfer_custom_impl_Yolo && \
    cp nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so \
    /app/deepstream/nvinfer/nvdsinfer_custom_impl_Yolo/ && \
    rm -rf /tmp/DeepStream-Yolo

# Python packages for DeepStream
COPY deepstream/requirements.txt /tmp/ds_requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/ds_requirements.txt

# Python packages for AI Consumer
COPY requirements.txt /tmp/app_requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/app_requirements.txt || true

# Copy application code
COPY . /app/

# Create models directory structure
RUN mkdir -p /app/models/onnx /app/models/trt-engines

# Default command (override in docker-compose)
CMD ["python3", "/app/deepstream/stream_manager_nvinfer.py"]
