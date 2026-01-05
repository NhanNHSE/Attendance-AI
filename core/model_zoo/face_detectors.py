from core.model_zoo.detectors.yolov5_face import YoloV5

def yolov5_face(model_path: str, backend, outputs, **kwargs):
    inference_backend = backend.DetectorInfer(model=model_path, output_order = outputs,**kwargs)
    model = YoloV5(inference_backend=inference_backend)
    return model