FROM insightface-cuda11

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=100 \
    PYTHONPATH=/app

WORKDIR /app
RUN apt-get update && apt-get install -y bash

## 1. Cài đặt System Dependencies TRƯỚC (Ít thay đổi -> Tận dụng Cache)
# Gom nhóm lệnh apt-get để giảm số lượng layer
RUN apt-get update && apt-get install -y --no-install-recommends \
    netcat-traditional \
    build-essential \
    libpq-dev \
    # Các thư viện cho OpenCV
    libgtk2.0-dev \
    pkg-config \
    libgl1-mesa-glx \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    libxcb-xinerama0

COPY ../onnxruntime_gpu-1.15.1-cp38-cp38-linux_aarch64.whl /app/

RUN python3 -m pip uninstall onnxruntime -y    

RUN python3 -m pip install --force-reinstall --no-cache-dir /app/onnxruntime_gpu-1.15.1-cp38-cp38-linux_aarch64.whl 
COPY . .

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Fix lỗi định dạng file từ Windows (CRLF -> LF)
RUN sed -i '1s/^\xEF\xBB\xBF//' /app/entrypoint.sh && \
    sed -i 's/\r$//' /app/entrypoint.sh && \
    chmod +x /app/entrypoint.sh

# Tạo user non-root để chạy app
# RUN addgroup --system appgroup && adduser --system --group appuser
# RUN chown -R appuser:appgroup /app
# USER appuser

ENTRYPOINT ["sh", "/app/entrypoint.sh"]

# --host 0.0.0.0 là BẮT BUỘC để server có thể được truy cập từ bên ngoài container
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]