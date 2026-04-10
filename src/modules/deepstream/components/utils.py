import queue
import ctypes
import numpy as np
import cv2
from typing import Optional, List
import logging

from src.modules.common.logger import logger
from src.modules.deepstream.core.models import DetectedFace

try:
    import pyds
    PYDS_AVAILABLE = True
except ImportError:
    PYDS_AVAILABLE = False
    logger.warning("pyds not available. Install DeepStream Python bindings.")

# ============================================
# Internal Queue
# ============================================
class DetectionQueue:
    """Queue for detected faces"""
    
    def __init__(self, maxsize: int = 1000):
        self._queue = queue.Queue(maxsize=maxsize)
        self._dropped = 0
    
    def put(self, face: DetectedFace) -> bool:
        try:
            self._queue.put_nowait(face)
            return True
        except queue.Full:
            self._dropped += 1
            if self._dropped % 100 == 0:
                logger.warning(f"Queue full, dropped {self._dropped} detections")
            return False
    
    def get(self, timeout: float = 1.0) -> Optional[DetectedFace]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def qsize(self) -> int:
        return self._queue.qsize()

# Global queue singleton to communicate between probe and publisher
detection_queue = DetectionQueue(maxsize=1000)

# ============================================
# Embedding Extraction from sgie Tensor Meta
# ============================================
def extract_embedding_from_obj(obj_meta) -> Optional[List[float]]:
    """
    Extract 512-dim L2-normalized embedding from sgie's output tensor meta.
    sgie must have output-tensor-meta=1 in config.
    """
    try:
        l_user = obj_meta.obj_user_meta_list
        while l_user is not None:
            try:
                user_meta = pyds.NvDsUserMeta.cast(l_user.data)
            except StopIteration:
                break
            
            if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                
                # Get first output layer (512-dim embedding)
                layer = pyds.get_nvds_LayerInfo(tensor_meta, 0)
                ptr = ctypes.cast(pyds.get_ptr(layer.buffer), ctypes.POINTER(ctypes.c_float))
                embedding = np.ctypeslib.as_array(ptr, shape=(512,)).copy()
                
                # Restore L2 Normalization (required for arcface/w600k before Cosine/Dot matching)
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                
                return embedding.tolist()
            
            try:
                l_user = l_user.next
            except StopIteration:
                break
    except Exception as e:
        logger.debug(f"Embedding extraction error: {e}")
    
    return None

def extract_face_crop(gst_buffer, frame_meta, x1, y1, x2, y2) -> Optional[bytes]:
    """
    Extract face crop from NvBufSurface.
    Returns JPEG encoded face image.
    """
    if not PYDS_AVAILABLE:
        return None
    
    try:
        n_frame = pyds.get_nvds_buf_surface(hash(gst_buffer), frame_meta.batch_id)
        if n_frame is None:
            return None
        
        frame_image = np.array(n_frame, copy=True, order='C')
        h, w = frame_image.shape[:2]
        
        face_h = y2 - y1
        face_w = x2 - x1
        pad_h = int(face_h * 0.1)
        pad_w = int(face_w * 0.1)
        
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)
        
        face = frame_image[y1:y2, x1:x2]
        if face.size == 0:
            return None
        
        face_resized = cv2.resize(face, (112, 112))
        _, encoded = cv2.imencode('.jpg', face_resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return encoded.tobytes()
        
    except Exception as e:
        logger.warning(f"Face crop extraction error: {e}")
        return None
