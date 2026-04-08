"""
TensorRT Backend for ArcFace Recognition
==========================================
Uses pre-built TensorRT engine (.engine) for face embedding extraction.
Engine must be built on the same GPU architecture (e.g., Jetson Orin NX).
"""

import cv2
import numpy as np

from src.core.model_zoo.exec_backends.base import BaseArcFace
from src.modules.common.logger import logger


class Arcface(BaseArcFace):
    """ArcFace recognition using TensorRT engine."""

    def __init__(self, rec_name='./models/trt-engines/w600k_r50/w600k_r50.engine',
                 input_mean=0., input_std=255., swapRB=True, **kwargs):
        self.engine_path = rec_name
        self.input_mean = input_mean
        self.input_std = input_std
        self.swapRB = swapRB

        # TensorRT runtime objects (initialized in prepare())
        self.engine = None
        self.context = None
        self.stream = None
        self.d_input = None
        self.d_output = None
        self.h_output = None
        self.input_shape = (1, 3, 112, 112)
        self.output_shape = (1, 512)

    def prepare(self, **kwargs):
        """Load TensorRT engine and allocate GPU memory."""
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401 - initializes CUDA context

        logger.info(f"Loading TensorRT engine: {self.engine_path}")

        # Load engine
        trt_logger = trt.Logger(trt.Logger.WARNING)
        with open(self.engine_path, 'rb') as f:
            runtime = trt.Runtime(trt_logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()

        # Get input/output shapes from engine
        # For dynamic batch engines, shape may contain -1; use batch=1
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = self.engine.get_binding_shape(i)
            # Replace dynamic dims (-1) with 1 for allocation
            resolved = tuple(max(1, d) for d in shape)
            if self.engine.binding_is_input(i):
                self.input_shape = resolved
                # Set explicit input shape for dynamic engine
                self.context.set_binding_shape(i, resolved)
                logger.info(f"  Input: {name} {shape} → resolved {resolved}")
            else:
                self.output_shape = resolved
                logger.info(f"  Output: {name} {shape} → resolved {resolved}")

        # Allocate GPU memory (batch=1)
        input_size = int(np.prod(self.input_shape)) * np.float32().nbytes
        output_size = int(np.prod(self.output_shape)) * np.float32().nbytes

        self.d_input = cuda.mem_alloc(input_size)
        self.d_output = cuda.mem_alloc(output_size)
        self.h_output = np.empty(self.output_shape, dtype=np.float32)
        self.stream = cuda.Stream()

        # Warmup
        logger.info("Warming up TensorRT ArcFace engine...")
        dummy = np.zeros(self.input_shape, dtype=np.float32)
        cuda.memcpy_htod_async(self.d_input, dummy, self.stream)
        self.context.execute_async_v2(
            bindings=[int(self.d_input), int(self.d_output)],
            stream_handle=self.stream.handle
        )
        self.stream.synchronize()
        logger.info("✅ TensorRT ArcFace engine ready!")

    def get_embedding(self, face_image):
        """
        Extract embedding from face image(s).

        Args:
            face_image: single image (H,W,3) or list of images

        Returns:
            numpy array of shape (N, 512)
        """
        import pycuda.driver as cuda

        if not isinstance(face_image, list):
            face_image = [face_image]

        img = np.stack(face_image)

        # Handle single image
        if img.ndim == 4 and img.shape[0] == 1:
            img = img[0]

        # Ensure BGR 3-channel
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        input_size = (self.input_shape[3], self.input_shape[2])  # (W, H)

        # Preprocess: same as ONNX backend
        blob = cv2.dnn.blobFromImage(
            img,
            1.0 / self.input_std,
            input_size,
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=self.swapRB,
            crop=False
        )

        # Ensure correct dtype
        blob = blob.astype(np.float32)

        # Copy input to GPU
        cuda.memcpy_htod_async(self.d_input, blob, self.stream)

        # Run inference
        self.context.execute_async_v2(
            bindings=[int(self.d_input), int(self.d_output)],
            stream_handle=self.stream.handle
        )

        # Copy output from GPU
        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()

        return self.h_output.copy()
