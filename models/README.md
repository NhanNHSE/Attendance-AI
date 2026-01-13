# 🤖 Models Directory

Thư mục chứa các AI model files.

## 📁 Cấu Trúc

```
models/
├── models.json           # Model configurations
├── onnx/                 # ONNX model files
│   ├── yolov5l-face.onnx
│   └── w600k_r50.onnx
├── pt/                   # PyTorch model files
│   └── *.pt
└── trt-engines/          # TensorRT engines
    ├── yolov5l-face.engine
    └── w600k_r50.engine
```

---

## 📋 Model Configurations (`models.json`)

```json
{
    "models": [
        {
            "name": "yolov5l-face",
            "type": "detector",
            "input_shape": [1, 3, 640, 640],
            "outputs": ["boxes", "scores", "landmarks"]
        },
        {
            "name": "w600k_r50",
            "type": "recognizer",
            "input_shape": [1, 3, 112, 112],
            "embedding_size": 512
        }
    ]
}
```

---

## 🔧 Supported Models

### Detectors
| Model | Size | mAP | Notes |
|-------|------|-----|-------|
| retinaface_r50 | 100MB | 90% | Balanced |
| yolov5l-face | 180MB | 94% | High accuracy |
| scrfd_10g | 15MB | 88% | Fast/lightweight |

### Recognizers
| Model | Size | LFW Acc | Notes |
|-------|------|---------|-------|
| arcface_r100 | 250MB | 99.77% | Highest accuracy |
| w600k_r50 | 100MB | 99.50% | ⭐ Recommended |
| glint360k_r50 | 100MB | 99.40% | Alternative |

---

## 🔄 Model Conversion

### ONNX → TensorRT

```bash
# Sử dụng tensorrt-converter
cd tensorrt-converter
docker-compose up --build

# Hoặc manual
/usr/src/tensorrt/bin/trtexec \
    --onnx=models/onnx/yolov5l-face.onnx \
    --saveEngine=models/trt-engines/yolov5l-face.engine \
    --fp16
```

---

## ⚙️ Backend Selection

| Backend | Platform | Performance | Notes |
|---------|----------|-------------|-------|
| `onnx` | All | Good | Default, CPU/GPU |
| `trt` | Jetson/NVIDIA GPU | Best | 2-3x faster |
| `triton` | Remote server | Scalable | Multi-model serving |

Set via environment:
```env
AI_MODELS_INFERENCE_BACKEND=onnx
```
