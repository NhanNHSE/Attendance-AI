"""
TensorRT Execution Backend for Jetson AGX Xavier
=================================================
Provides TensorRT inference support for face detection and recognition models.
Optimized for JetPack 5.1.3 với CUDA 11.4 và TensorRT 8.5.

Note: This module requires:
- tensorrt (installed via JetPack)
- pycuda
- cuda-python (optional)
"""

from typing import List, Optional
import numpy as np
import os

from core.model_zoo.exec_backends.base import (
    BaseArcFace,
    BaseDetectorInfer,
)
from logger import logger

# TensorRT import với error handling
TRT_AVAILABLE = False
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # Required for CUDA context
    TRT_AVAILABLE = True
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    logger.info(f"✅ TensorRT {trt.__version__} available")
except ImportError as e:
    logger.warning(f"⚠️ TensorRT not available: {e}")
    logger.warning("   Falling back to ONNX Runtime. Install TensorRT on Jetson for best performance.")


class TRTInferenceError(Exception):
    """Exception for TensorRT inference errors"""
    pass


class HostDeviceMem:
    """Helper class for managing host and device memory"""
    def __init__(self, host_mem, device_mem, shape, dtype):
        self.host = host_mem
        self.device = device_mem
        self.shape = shape
        self.dtype = dtype


def allocate_buffers(engine, batch_size: int = 1):
    """
    Allocate host and device buffers for TensorRT engine.
    
    Returns:
        inputs: List of HostDeviceMem for inputs
        outputs: List of HostDeviceMem for outputs
        bindings: List of device buffer pointers
        stream: CUDA stream
    """
    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        tensor_shape = engine.get_tensor_shape(tensor_name)
        tensor_dtype = engine.get_tensor_dtype(tensor_name)
        
        # Handle dynamic batch size
        if tensor_shape[0] == -1:
            tensor_shape = (batch_size,) + tuple(tensor_shape[1:])
        
        # Convert TensorRT dtype to numpy dtype
        if tensor_dtype == trt.float32:
            np_dtype = np.float32
        elif tensor_dtype == trt.float16:
            np_dtype = np.float16
        elif tensor_dtype == trt.int32:
            np_dtype = np.int32
        elif tensor_dtype == trt.int8:
            np_dtype = np.int8
        else:
            np_dtype = np.float32
        
        size = int(np.prod(tensor_shape))
        
        # Allocate host and device memory
        host_mem = cuda.pagelocked_empty(size, np_dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(device_mem))
        
        mem = HostDeviceMem(host_mem, device_mem, tensor_shape, np_dtype)
        
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            inputs.append(mem)
        else:
            outputs.append(mem)
    
    return inputs, outputs, bindings, stream


class DetectorInferTRT(BaseDetectorInfer):
    """
    TensorRT inference backend for face detection.
    Optimized for Jetson AGX Xavier.
    """
    
    def __init__(
        self,
        engine_path: str = None,
        model: str = None,  # For compatibility with ONNX backend signature
        output_order: List[str] = None,
        max_batch_size: int = 1,
        **kwargs
    ):
        if not TRT_AVAILABLE:
            raise ImportError("TensorRT is not available. Please install on Jetson.")
        
        # Support both 'engine_path' and 'model' parameter names
        self.engine_path = engine_path or model
        
        if self.engine_path is None:
            raise ValueError("Engine path must be provided")
        
        # Convert ONNX path to TRT engine path if needed
        if self.engine_path.endswith('.onnx'):
            self.engine_path = self._convert_onnx_path_to_trt(self.engine_path)
        
        self.max_batch_size = max_batch_size
        self.output_order = output_order
        
        # Load TensorRT engine
        self.engine = self._load_engine()
        self.context = self.engine.create_execution_context()
        
        # Allocate buffers
        self.inputs, self.outputs, self.bindings, self.stream = \
            allocate_buffers(self.engine, max_batch_size)
        
        # Get input/output shapes
        self.input_shape = self.inputs[0].shape
        self.out_shapes = [out.shape for out in self.outputs]
        
        logger.info(f"🚀 TensorRT Detector loaded: {self.engine_path}")
        logger.info(f"   Input shape: {self.input_shape}")
        logger.info(f"   Output shapes: {self.out_shapes}")
    
    def _convert_onnx_path_to_trt(self, onnx_path: str) -> str:
        """Convert ONNX model path to TensorRT engine path"""
        # models/onnx/yolov11n-face/yolov11n-face.onnx 
        # -> models/trt-engines/yolov11n-face/yolov11n-face.engine
        trt_path = onnx_path.replace('/onnx/', '/trt-engines/')
        trt_path = trt_path.replace('\\onnx\\', '\\trt-engines\\')
        trt_path = trt_path.replace('.onnx', '.engine')
        return trt_path
    
    def _load_engine(self):
        """Load TensorRT engine from file"""
        if not os.path.exists(self.engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")
        
        with open(self.engine_path, 'rb') as f:
            engine_data = f.read()
        
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(engine_data)
        
        if engine is None:
            raise TRTInferenceError(f"Failed to load TensorRT engine: {self.engine_path}")
        
        return engine
    
    def prepare(self, **kwargs):
        """Warm up the engine"""
        logger.info("🔥 Warming up TensorRT detection engine...")
        dummy = np.zeros(self.input_shape, dtype=np.float32)
        self.run(dummy)
    
    def run(self, input_data: np.ndarray, **kwargs) -> List[np.ndarray]:
        """
        Run inference on input data.
        
        Args:
            input_data: NCHW format numpy array
        
        Returns:
            List of output numpy arrays
        """
        # Flatten input and copy to host buffer
        np.copyto(self.inputs[0].host, input_data.ravel())
        
        # Copy input to device
        cuda.memcpy_htod_async(
            self.inputs[0].device,
            self.inputs[0].host,
            self.stream
        )
        
        # Set tensor addresses
        for i, inp in enumerate(self.inputs):
            tensor_name = self.engine.get_tensor_name(i)
            self.context.set_tensor_address(tensor_name, int(inp.device))
        
        for i, out in enumerate(self.outputs):
            tensor_name = self.engine.get_tensor_name(len(self.inputs) + i)
            self.context.set_tensor_address(tensor_name, int(out.device))
        
        # Execute inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        # Copy outputs back to host
        outputs = []
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out.host, out.device, self.stream)
        
        # Synchronize
        self.stream.synchronize()
        
        # Reshape outputs
        for out in self.outputs:
            outputs.append(out.host.reshape(out.shape))
        
        return outputs


class ArcfaceTRT(BaseArcFace):
    """
    TensorRT inference backend for ArcFace recognition.
    Optimized for Jetson AGX Xavier.
    """
    
    def __init__(
        self,
        engine_path: str = None,
        rec_name: str = None,  # For compatibility
        max_batch_size: int = 1,
        **kwargs
    ):
        if not TRT_AVAILABLE:
            raise ImportError("TensorRT is not available. Please install on Jetson.")
        
        self.engine_path = engine_path or rec_name
        
        if self.engine_path is None:
            raise ValueError("Engine path must be provided")
        
        # Convert ONNX path to TRT engine path if needed
        if self.engine_path.endswith('.onnx'):
            self.engine_path = self._convert_onnx_path_to_trt(self.engine_path)
        
        self.max_batch_size = max_batch_size
        
        # Load engine
        self.engine = self._load_engine()
        self.context = self.engine.create_execution_context()
        
        # Allocate buffers
        self.inputs, self.outputs, self.bindings, self.stream = \
            allocate_buffers(self.engine, max_batch_size)
        
        self.input_shape = self.inputs[0].shape
        
        logger.info(f"🚀 TensorRT ArcFace loaded: {self.engine_path}")
        logger.info(f"   Input shape: {self.input_shape}")
    
    def _convert_onnx_path_to_trt(self, onnx_path: str) -> str:
        """Convert ONNX model path to TensorRT engine path"""
        trt_path = onnx_path.replace('/onnx/', '/trt-engines/')
        trt_path = trt_path.replace('\\onnx\\', '\\trt-engines\\')
        trt_path = trt_path.replace('.onnx', '.engine')
        return trt_path
    
    def _load_engine(self):
        """Load TensorRT engine from file"""
        if not os.path.exists(self.engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")
        
        with open(self.engine_path, 'rb') as f:
            engine_data = f.read()
        
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(engine_data)
        
        if engine is None:
            raise TRTInferenceError(f"Failed to load TensorRT engine: {self.engine_path}")
        
        return engine
    
    def prepare(self, **kwargs):
        """Warm up the engine"""
        logger.info("🔥 Warming up TensorRT ArcFace engine...")
        dummy = np.zeros(self.input_shape, dtype=np.float32)
        self.get_embedding([np.zeros((112, 112, 3), dtype=np.uint8)])
    
    def get_embedding(self, face_images) -> np.ndarray:
        """
        Extract face embeddings.
        
        Args:
            face_images: List of BGR images (112x112)
        
        Returns:
            Embeddings array (N, 512)
        """
        import cv2
        
        if not isinstance(face_images, list):
            face_images = [face_images]
        
        # Preprocess: BGR -> RGB, normalize, NCHW
        batch = []
        for img in face_images:
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            
            # BGR to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Normalize to [0, 1] and transpose to CHW
            img_norm = img_rgb.astype(np.float32) / 255.0
            img_chw = np.transpose(img_norm, (2, 0, 1))
            batch.append(img_chw)
        
        input_data = np.stack(batch, axis=0)
        
        # Run inference
        np.copyto(self.inputs[0].host, input_data.ravel())
        
        cuda.memcpy_htod_async(
            self.inputs[0].device,
            self.inputs[0].host,
            self.stream
        )
        
        for i, inp in enumerate(self.inputs):
            tensor_name = self.engine.get_tensor_name(i)
            self.context.set_tensor_address(tensor_name, int(inp.device))
        
        for i, out in enumerate(self.outputs):
            tensor_name = self.engine.get_tensor_name(len(self.inputs) + i)
            self.context.set_tensor_address(tensor_name, int(out.device))
        
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out.host, out.device, self.stream)
        
        self.stream.synchronize()
        
        embeddings = self.outputs[0].host.reshape(-1, 512)
        return embeddings[:len(face_images)]


# Module-level check
if not TRT_AVAILABLE:
    # Create dummy classes for compatibility when TensorRT is not available
    class DetectorInferTRT:
        def __init__(self, *args, **kwargs):
            raise ImportError("TensorRT not available. Use ONNX backend instead.")
    
    class ArcfaceTRT:
        def __init__(self, *args, **kwargs):
            raise ImportError("TensorRT not available. Use ONNX backend instead.")
