from core.model_zoo.detectors.yolov5_face import YoloV5
from core.model_zoo.detectors.yolov11_face import YoloV11


def yolov5_face(model_path: str, backend, outputs, **kwargs):
    inference_backend = backend.DetectorInfer(model=model_path, output_order=outputs, **kwargs)
    model = YoloV5(inference_backend=inference_backend)
    return model


def yolov11_face(model_path: str, backend, outputs, **kwargs):
    """
    Factory function cho YOLOv11-face detector.
    
    Output format: [1, 5, 8400]
    - 5 values: [x_center, y_center, width, height, confidence]
    - Không có landmarks (sử dụng pseudo landmarks)
    """
    inference_backend = backend.DetectorInfer(model=model_path, output_order=outputs, **kwargs)
    model = YoloV11(inference_backend=inference_backend)
    return model