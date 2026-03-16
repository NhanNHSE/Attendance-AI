FROM huynnq3/insightface-cuda11:latest

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HOME=/home/appuser 

USER root

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    # --- System & Build Tools ---
    bash \
    build-essential \
    pkg-config \
    curl \
    netcat-traditional \
    # Audio
    libasound2-dev \
    libportaudio2 \
    portaudio19-dev \
    alsa-utils \
    ffmpeg \
    # ---(UI/Video) ---
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgtk2.0-dev \
    libxcb-xinerama0 \
    libgl1-mesa-glx \
    # --- Database (Postgres) ---
    libpq-dev \
    # OpenMP TLS
    libgomp1 \
    libopenblas-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENV LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1
ENV OMP_NUM_THREADS=1

#install onnxruntime-gpu for python3.8-cuda11    
COPY ../onnxruntime_gpu-1.15.1-cp38-cp38-linux_aarch64.whl /app/
COPY ../torch-2.0.0a0+8aa34602.nv23.03-cp38-cp38-linux_aarch64.whl /app/

RUN python3 -m pip uninstall onnxruntime -y    

RUN python3 -m pip uninstall -y torch torchvision torchaudio || true && \
    python3 -m pip install --no-cache-dir /app/torch-2.0.0a0+8aa34602.nv23.03-cp38-cp38-linux_aarch64.whl

RUN python3 -m pip install --force-reinstall --no-cache-dir /app/onnxruntime_gpu-1.15.1-cp38-cp38-linux_aarch64.whl
# RUN python3 -m pip install --no-cache-dir scikit-learn==1.2.2

COPY . .

COPY requirements.txt .

RUN python3 -m pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir -r requirements.txt
RUN rm -f /usr/local/lib/python3.8/dist-packages/scikit_learn.libs/libgomp*.so* && \
    ln -s /usr/lib/aarch64-linux-gnu/libgomp.so.1 \
    /usr/local/lib/python3.8/dist-packages/scikit_learn.libs/libgomp-d22c30c5.so.1.0.0

RUN addgroup --system appgroup && \
    adduser --system --ingroup appgroup --home /home/appuser --shell /bin/sh appuser && \
    adduser appuser audio

CMD ["python3", "main.py"]