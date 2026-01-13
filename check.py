import onnx
model = onnx.load("models/onnx/yolov11n-face/yolov11n-face.onnx")
for output in model.graph.output:
    print(output.name, [d.dim_value for d in output.type.tensor_type.shape.dim])