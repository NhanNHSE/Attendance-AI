# TensorRT Converter for Jetson AGX Xavier

Docker đơn giản để convert ONNX → TensorRT trên Jetson.

## 🚀 Sử dụng

### 1. Build image
```bash
cd tensorrt-converter
docker compose build
```

### 2. Vào container
```bash
docker compose run --rm trt-converter
```

### 3. Trong container - Convert PT → ONNX
```python
python3 -c "
from ultralytics import YOLO
model = YOLO('/models/pt/yolov11n-face.pt')
model.export(format='onnx', imgsz=640, simplify=True)
"
```

### 4. Trong container - Convert ONNX → TensorRT
```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=/models/onnx/w600k_r50/w600k_r50.onnx \
    --saveEngine=/models/trt-engines/w600k_r50.engine \
    --fp16
```
/usr/src/tensorrt/bin/trtexec \
    --onnx=/models/pt/yolov11n-face.onnx \
    --saveEngine=/models/trt-engines/yolov11n-face.engine \
    --fp16
## � Cấu trúc thư mục

```
models/
├── pt/              ← Đặt file .pt vào đây
├── onnx/            ← Output ONNX
└── trt-engines/     ← Output TensorRT engine
```
