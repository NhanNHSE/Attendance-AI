from typing import List
import cv2
import numpy as np
import onnxruntime as ort

from core.model_zoo.exec_backends.base import (
    BaseArcFace,
    BaseFaceGenderAge,
    BaseMaskDetection,
    BaseDetectorInfer,
)
from logger import logger


# =========================================================
# ONNX Runtime GPU provider helper (Jetson-safe)
# =========================================================

def get_onnx_providers():
    available = ort.get_available_providers()
    logger.info(f"🧠 ONNX Runtime available providers: {available}")

    providers = []

    # ✅ Jetson BEST PRACTICE: TensorRT FIRST
    if "TensorrtExecutionProvider" in available:
        logger.info("⚡ Using TensorRTExecutionProvider (Jetson best)")
        providers.append("TensorrtExecutionProvider")

    # ⚠️ CUDA ONLY IF SAFE
    if "CUDAExecutionProvider" in available:
        try:
            # test cuda device count
            import pycuda.driver as cuda
            cuda.init()
            if cuda.Device.count() > 0:
                logger.info("🚀 CUDA device available, enabling CUDAExecutionProvider")
                providers.append("CUDAExecutionProvider")
            else:
                logger.warning("⚠️ CUDA detected but no GPU device usable")
        except Exception as e:
            logger.warning(f"⚠️ CUDA check failed, skip CUDAExecutionProvider: {e}")

    # ✅ ALWAYS CPU FALLBACK
    providers.append("CPUExecutionProvider")

    return providers



def create_session(model_path: str) -> ort.InferenceSession:
    providers = get_onnx_providers()
    return ort.InferenceSession(model_path, providers=providers)


# =========================================================
# ArcFace
# =========================================================

class Arcface(BaseArcFace):
    def __init__(
        self,
        rec_name="./models/onnx/arcface_r100_v1/arcface_r100_v1.onnx",
        input_mean=0.0,
        input_std=1.0,
        swapRB=True,
        **kwargs,
    ):
        self.rec_model = create_session(rec_name)
        self.input_mean = input_mean
        self.input_std = input_std
        self.swapRB = swapRB
        self.outputs = [o.name for o in self.rec_model.get_outputs()]

    def prepare(self, **kwargs) -> None:
        logger.info("🔥 Warming up ArcFace ONNX Runtime engine...")
        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        self.rec_model.run(
            self.outputs,
            {self.rec_model.get_inputs()[0].name: dummy},
        )

    def get_embedding(self, face_image):
        if not isinstance(face_image, list):
            face_image = [face_image]

        img = face_image[0]

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        input_size = (112, 112)

        blob = cv2.dnn.blobFromImage(
            img,
            1.0 / self.input_std,
            input_size,
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=self.swapRB,
            crop=False,
        )

        out = self.rec_model.run(
            self.outputs,
            {self.rec_model.get_inputs()[0].name: blob},
        )

        return out[0]


# =========================================================
# Gender / Age
# =========================================================

class FaceGenderage(BaseFaceGenderAge):
    def __init__(
        self,
        rec_name="./models/onnx/genderage_v1/genderage_v1.onnx",
        outputs=None,
        **kwargs,
    ):
        self.rec_model = create_session(rec_name)
        self.input = self.rec_model.get_inputs()[0]
        self.outputs = outputs or [o.name for o in self.rec_model.get_outputs()]

    def prepare(self, **kwargs):
        logger.info("🔥 Warming up GenderAge ONNX Runtime engine...")
        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        self.rec_model.run(
            self.outputs,
            {self.input.name: dummy},
        )

    def get(self, face_img):
        if not isinstance(face_img, list):
            face_img = [face_img]

        imgs = np.stack(face_img).astype(np.float32)

        ret = self.rec_model.run(self.outputs, {self.input.name: imgs})[0]

        results = []
        for e in ret:
            g = e[0:2]
            gender = int(np.argmax(g))
            age = int(np.argmax(e[2:202].reshape(100, 2), axis=1).sum())
            results.append((gender, age))

        return results


# =========================================================
# Mask Detection
# =========================================================

class MaskDetection(BaseMaskDetection):
    def __init__(
        self,
        rec_name="./models/onnx/genderage_v1/genderage_v1.onnx",
        outputs=None,
        **kwargs,
    ):
        self.rec_model = create_session(rec_name)
        self.input = self.rec_model.get_inputs()[0]
        self.outputs = outputs or [o.name for o in self.rec_model.get_outputs()]

    def prepare(self, **kwargs):
        logger.info("🔥 Warming up MaskDetection ONNX Runtime engine...")
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        self.rec_model.run(
            self.outputs,
            {self.input.name: dummy},
        )

    def get(self, face_img):
        if not isinstance(face_img, list):
            face_img = [face_img]

        imgs = np.stack(face_img).astype(np.float32)
        imgs = imgs / 127.5 - 1.0

        ret = self.rec_model.run(self.outputs, {self.input.name: imgs})[0]
        return [(float(e[0]), float(e[1])) for e in ret]


# =========================================================
# Face Detector
# =========================================================

class DetectorInfer(BaseDetectorInfer):
    def __init__(
        self,
        model="./models/onnx/centerface/centerface.onnx",
        output_order=None,
        **kwargs,
    ) -> None:
        self.rec_model = create_session(model)
        logger.info("🚀 Face Detector ONNX Runtime started")

        self.input = self.rec_model.get_inputs()[0]
        self.output_order = output_order or [o.name for o in self.rec_model.get_outputs()]
        self.out_shapes = None
        self.input_shape = tuple(self.input.shape)

        logger.info(f"Detector input shape: {self.input_shape}")

    def prepare(self, **kwargs) -> None:
        logger.info("🔥 Warming up face detection ONNX Runtime engine...")
        dummy = np.zeros(self.input_shape, dtype=np.float32)
        self.rec_model.run(
            self.output_order,
            {self.input.name: dummy},
        )

    def run(self, input) -> List[np.ndarray]:
        return self.rec_model.run(self.output_order, {self.input.name: input})
