from typing import List
import cv2
import numpy as np
import onnxruntime as ort

from core.model_zoo.exec_backends.base import BaseArcFace, BaseFaceGenderAge, BaseMaskDetection, BaseDetectorInfer
from logger import logger

# def get_onnx_providers():
#     available = ort.get_available_providers()
#     logger.info(f"ONNX Runtime available providers: {available}")

#     providers = []

#     # TensorRT
#     if "TensorrtExecutionProvider" in available:
#         logger.info("⚡ Using TensorRTExecutionProvider (Jetson best)")
#         providers.append("TensorrtExecutionProvider")

#     # CUDA
#     if "CUDAExecutionProvider" in available:
#         try:
#             # test cuda device count
#             import pycuda.driver as cuda
#             cuda.init()
#             if cuda.Device.count() > 0:
#                 logger.info("CUDA device available, enabling CUDAExecutionProvider")
#                 providers.append("CUDAExecutionProvider")
#             else:
#                 logger.warning("⚠️ CUDA detected but no GPU device usable")
#         except Exception as e:
#             logger.warning(f"⚠️ CUDA check failed, skip CUDAExecutionProvider: {e}")

#     # CPU FALLBACK
#     providers.append("CPUExecutionProvider")

#     return providers

def get_onnx_providers():
    available = ort.get_available_providers()
    logger.info(f"ONNX Runtime available providers: {available}")

    providers = []

    # TensorRT
    if "TensorrtExecutionProvider" in available:
        logger.info("⚡ Using TensorRTExecutionProvider (Jetson best)")

        trt_provider_options = {
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "/app/models/trt-engines",  # ⚠️ phải mount volume
            "trt_fp16_enable": True,  # Jetson nên bật
            "trt_max_workspace_size": 2 << 30,  # 1GB (tùy RAM)
        }

        providers.append(("TensorrtExecutionProvider", trt_provider_options))

    # CUDA
    if "CUDAExecutionProvider" in available:
        try:
            import pycuda.driver as cuda
            cuda.init()
            if cuda.Device.count() > 0:
                logger.info("CUDA device available, enabling CUDAExecutionProvider")
                providers.append("CUDAExecutionProvider")
            else:
                logger.warning("⚠️ CUDA detected but no GPU device usable")
        except Exception as e:
            logger.warning(f"⚠️ CUDA check failed, skip CUDAExecutionProvider: {e}")

    # CPU FALLBACK
    providers.append("CPUExecutionProvider")

    return providers

# def create_session(model_path: str) -> ort.InferenceSession:
#     providers = get_onnx_providers()
#     return ort.InferenceSession(model_path, providers=providers)

def create_session(model_path: str) -> ort.InferenceSession:
    providers = get_onnx_providers()

    so = ort.SessionOptions()
    so.log_severity_level = 2  # giảm log spam
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(
        model_path,
        sess_options=so,
        providers=providers
    )

class Arcface(BaseArcFace):
    def __init__(self, rec_name='./models/onnx/arcface_r100_v1/arcface_r100_v1.onnx', input_mean = 0., input_std = 1., swapRB=True, **kwargs):
        self.rec_model = create_session(rec_name)
        self.input_mean =input_mean
        self.input_std = input_std
        self.swapRB = swapRB
        self.outputs = [e.name for e in self.rec_model.get_outputs()]

    
    def prepare(self, **kwargs) -> None:
        logger.info("Warming up ArcFace ONNX Runtime engine...")
        self.rec_model.run(self.outputs, {self.rec_model.get_inputs()[0].name: [np.zeros((3, 112, 112), np.float32)]})
    
    def get_embedding(self, face_image):
        if not isinstance(face_image, list):
            face_image = [face_image]
        
        face_img = np.stack(face_image)

        # print("face_img.shape:", face_img.shape)
        


        input_size = tuple(face_image[0].shape[0:2][::-1])
        # print("input_size:", input_size)
        # là một hàm tiền xử lý ảnh trong OpenCV (module cv2.dnn) để chuẩn bị đầu vào cho mô hình Deep Learning (thường là ONNX, TensorRT, hay OpenCV DNN backend).
        # Hàm này chuyển đổi một hoặc nhiều ảnh đầu vào (images) thành tensor 4 chiều (NCHW), gọi là blob, để mô hình có thể nhận dạng được.



        # blob = cv2.dnn.blobFromImage(
        #     face_img, 1.0 / self.input_std, input_size, (self.input_mean, self.input_mean, self.input_mean), swapRB=self.swapRB
        # )

        img = face_img
        # BỎ batch dim nếu có (N=1)
        if img.ndim == 4 and img.shape[0] == 1:
            img = img[0]

        # Đảm bảo có 3 kênh
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # (tuỳ chọn) ép dtype về uint8 nếu pipeline của bạn dùng ảnh 8-bit
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        # Fallback size an toàn (ArcFace thường 112x112)
        if input_size is None or 0 in input_size or None in input_size:
            input_size = (112, 112)


        # img = face_img  # Ảnh đầu vào

        # print("===== BẮT ĐẦU XỬ LÝ ẢNH =====")
        # print(f"Loại dữ liệu ban đầu: {type(img)}")
        # if isinstance(img, np.ndarray):
        #     print(f"Shape ban đầu: {img.shape}, dtype: {img.dtype}")
        # else:
        #     print("Cảnh báo: ảnh không phải numpy array!")

        # # BỎ batch dim nếu có (N=1)
        # if img.ndim == 4 and img.shape[0] == 1:
        #     print(f"Phát hiện batch dim: {img.shape}, bỏ đi dim đầu.")
        #     img = img[0]
        #     print(f"Shape sau khi bỏ batch: {img.shape}")

        # # Đảm bảo có 3 kênh
        # if img.ndim == 2:
        #     print("Phát hiện ảnh grayscale, chuyển sang BGR.")
        #     img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        #     print(f"Shape sau khi chuyển: {img.shape}")

        # # (tuỳ chọn) ép dtype về uint8 nếu pipeline của bạn dùng ảnh 8-bit
        # if img.dtype != np.uint8:
        #     print(f"Đổi dtype từ {img.dtype} → uint8 (chuẩn hóa về 0–255).")
        #     img = np.clip(img, 0, 255).astype(np.uint8)

        # # Fallback size an toàn (ArcFace thường 112x112)
        # if input_size is None or 0 in input_size or None in input_size:
        #     print(f"Input size không hợp lệ ({input_size}), dùng fallback (112, 112).")
        #     input_size = (112, 112)
        # else:
        #     print(f"Input size hợp lệ: {input_size}")

        # print("===== KẾT QUẢ SAU XỬ LÝ =====")
        # print(f"Shape cuối cùng: {img.shape}")
        # print(f"Dtype cuối cùng: {img.dtype}")
        # print(f"Input size: {input_size}")
        # print("===============================")


        blob = cv2.dnn.blobFromImage(
            img,
            1.0 / self.input_std,
            input_size,  # (width, height) - 112x112 thì không khác
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=self.swapRB,
            crop=False
        )

        net_out = self.rec_model.run(self.outputs,{self.rec_model.get_inputs()[0].name: blob})
        return net_out[0]
    

class FaceGenderage(BaseFaceGenderAge):

    def __init__(self, rec_name='./models/onnx/genderage_v1/genderage_v1.onnx', outputs=None, **kwargs):
        self.rec_model = create_session(rec_name)
        self.input = self.rec_model.get_inputs()[0]
        if outputs is None:
            outputs = [e.name for e in self.rec_model.get_outputs()]
        self.outputs = outputs

    # warmup
    def prepare(self, **kwargs):
        logger.info("Warming up GenderAge ONNX Runtime engine...")
        self.rec_model.run(self.outputs,
                           {self.rec_model.get_inputs()[0].name: [np.zeros(tuple(self.input.shape[1:]), np.float32)]})

    def get(self, face_img):
        if not isinstance(face_img, list):
            face_img = [face_img]

        face_img = np.stack(face_img)
        imgs = face_img.copy()

        if not face_img[0].shape == (3, 112, 112):
            input_size = tuple(face_img[0].shape[0:2][::-1])
            imgs = cv2.dnn.blobFromImages(face_img, 1.0, input_size,
                                          (0., 0., 0.), swapRB=True)

        _ga = []

        ret = self.rec_model.run(self.outputs, {self.input.name: imgs})[0]
        for e in ret:
            e = np.expand_dims(e, axis=0)
            g = e[:, 0:2].flatten()
            gender = np.argmax(g)
            a = e[:, 2:202].reshape((100, 2))
            a = np.argmax(a, axis=1)
            age = int(sum(a))
            _ga.append((gender, age))
        return _ga


class MaskDetection(BaseMaskDetection):

    def __init__(self, rec_name='./models/onnx/genderage_v1/genderage_v1.onnx', outputs=None, **kwargs):
        self.rec_model = create_session(rec_name)
        self.input = self.rec_model.get_inputs()[0]
        if outputs is None:
            outputs = [e.name for e in self.rec_model.get_outputs()]
        self.outputs = outputs

    # warmup
    def prepare(self, **kwargs):
        logger.info("Warming up mask detection ONNX Runtime engine...")
        self.rec_model.run(self.outputs,
                           {self.rec_model.get_inputs()[0].name: [np.zeros(tuple(self.input.shape[1:]), np.float32)]})

    def get(self, face_img):
        if not isinstance(face_img, list):
            face_img = [face_img]
        if not self.input.shape[1:3] == [112, 112]:
            for i, img in enumerate(face_img):
                img = cv2.resize(img, (224, 224))
                face_img[i] = img
            face_img = np.stack(face_img)

        face_img = np.multiply(face_img, 1 / 127.5, dtype='float32') - 1.
        _mask = []

        ret = self.rec_model.run(self.outputs, {self.input.name: face_img})[0]
        for e in ret:
            mask = e[0]
            no_mask = e[1]
            _mask.append((mask, no_mask))
        return _mask

class DetectorInfer(BaseDetectorInfer):
    def __init__(self, model: str ='./models/onnx/centerface/centerface.onnx', output_order=None, **kwargs) -> None:
        self.rec_model = create_session(model)
        logger.info('Detector started')
        self.input = self.rec_model.get_inputs()[0]
        self.input_dtype = self.input.type
        if self.input_dtype == 'tensor(float)':
            self.input_dtype = np.float32
        else:
            self.input_dtype = np.uint8

        self.output_order = output_order
        self.out_shapes = None
        self.input_shape = tuple(self.input.shape)
        print(f"self.input_shape (DetectorInfer): {self.input_shape}")
    
    def prepare(self, **kwargs) -> None:
        logger.info("Warming up face detection ONNX Runtime engine...")
        if self.output_order is None:
            self.output_order = [e.name for e in self.rec_model.get_outputs()]
        
        self.out_shapes = [e.shape for e in self.rec_model.get_outputs()]

        self.rec_model.run(self.output_order,
                           {self.rec_model.get_inputs()[0].name: [
                               np.zeros(tuple(self.input.shape[1:]), self.input_dtype)]})

    # def prepare(self, input_size=(640, 640), batch_size=1, channels=3, **kwargs) -> None:
    #     logger.info("Warming up face detection ONNX Runtime engine...")
    #     if self.output_order is None:
    #         self.output_order = [e.name for e in self.rec_model.get_outputs()]
    #     self.out_shapes = [e.shape for e in self.rec_model.get_outputs()]

    #     W, H = input_size
    #     warmup = np.zeros((batch_size, channels, H, W), dtype=self.input_dtype)
    #     self.rec_model.run(self.output_order, {self.input.name: warmup})
            
    
    def run(self, input) -> List[np.ndarray]:
        net_out = self.rec_model.run(self.output_order, {self.input.name: input})
        return net_out

# python -m app.core.model_zoo.exec_backends.onnxrt_backend
if __name__ == "__main__":
    from numba import njit

    @njit(cache=True)
    def nms(dets, thresh=0.4):
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]

        return keep

    @njit(cache=True, fastmath=True)
    def xywh2xyxy(x):
        # Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
        x[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
        x[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
        x[:, 2] = x[:, 0] + x[:, 2]  # bottom right x
        x[:, 3] = x[:, 1] + x[:, 3]  # bottom right y
        return x


    @njit(cache=True, fastmath=True)
    def _filter(dets, threshold, nms_threshold):
        order = np.where(dets[:, 4] >= threshold)[0]
        dets = dets[order, :]
        pre_det = dets[:, 0:5]
        lmks = dets[:, 5:15]
        pre_det = xywh2xyxy(pre_det)
        keep = nms(pre_det, thresh=nms_threshold)
        keep = np.asarray(keep)
        det_out = pre_det[keep, :]
        lmks = lmks[keep, :]
        lmks = lmks.reshape((lmks.shape[0], -1, 2))
        return det_out, lmks

    def postprocess( net_outs, threshold=0.6):
        """
        Process network outputs

        :param net_outs: Network outputs
        :param threshold: Confidence threshold
        :return: filtered bboxes, keypoints and scores
        """

        batch_size = 1
        dets_list = []
        kpss_list = []

        for i in range(batch_size):
            dets = net_outs[0][i]
            det_out, lmks = _filter(dets, threshold, 0.4)
            dets_list.append(det_out)
            kpss_list.append(lmks)

        return dets_list, kpss_list
    detector = DetectorInfer(model=r'D:\SDT_solution\sdt_vision\icare\models\onnx\yolov5l-face\yolov5l-face.onnx')
    img = cv2.imread(r'D:\SDT_solution\sdt_vision\icare\anh1.png')
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    detector.prepare()

    resized = cv2.resize(img_rgb, (640, 640))
    input_size = tuple(resized.shape[0:2][::-1])
    input_blob = cv2.dnn.blobFromImages(
                [resized], 1.0 / 255., input_size, 0., swapRB=True
            )

    # 3) Chạy inference
    outputs = detector.run(input_blob)
    # print(type(outputs))
    # for out in outputs:
    #     print(type(out))

    bboxes, landmarks = postprocess(outputs)

    boxes = [e[:, 0:4] for e in bboxes]
    probs = [e[:, 4] for e in bboxes]
    for i, box in enumerate(boxes[0]):
        x1, y1, x2, y2 = box.astype(int)
        conf = probs[0][i]

        # Vẽ bounding box
        cv2.rectangle(resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(resized, f"{conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Hiển thị ảnh kết quả
    cv2.imshow("Detection", cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    