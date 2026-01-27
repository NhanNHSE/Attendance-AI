FROM huynnq3/insightface-cuda11:latest

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HOME=/home/appuser

USER root

WORKDIR /app
RUN apt-get update && apt-get install -y bash

RUN apt-get update && apt-get install -y --no-install-recommends \
    portaudio19-dev \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    ffmpeg \
    #from old icare dockerfile
    netcat-traditional \
    libpq-dev \
    libgtk2.0-dev \
    libxcb-xinerama0 \
    pkg-config \
    libgl1-mesa-glx \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

#install onnxruntime-gpu for python3.8-cuda11    
COPY ../onnxruntime_gpu-1.15.1-cp38-cp38-linux_aarch64.whl /app/

RUN python3 -m pip uninstall onnxruntime -y    

RUN python3 -m pip install --force-reinstall --no-cache-dir /app/onnxruntime_gpu-1.15.1-cp38-cp38-linux_aarch64.whl 
COPY . .

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir -r requirements.txt

RUN addgroup --system appgroup && \
    adduser --system --ingroup appgroup --home /home/appuser --shell /bin/sh appuser && \
    adduser appuser audio

CMD ["python3", "main.py"]

