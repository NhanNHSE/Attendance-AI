FROM huynnq3/insightface-cuda11:latest

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app
RUN apt-get update && apt-get install -y bash

# Cài đặt đầy đủ dependencies cho AI và xử lý Video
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
# requirements.txt này chứa: insightface, onnxruntime-gpu (hoặc cpu), opencv-python, v.v.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

CMD ["python3", "main.py"]
