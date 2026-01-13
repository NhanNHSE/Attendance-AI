"""
YOLOv11-Face Detector
=====================
YOLOv11n-face detector với output format: [1, 5, 8400]
- 5 values: [x_center, y_center, width, height, confidence]
- 8400: detection candidates

Khác biệt với YOLOv5-face:
- KHÔNG có landmarks (sẽ dùng simple crop thay vì aligned crop)
- Output transposed: (5, 8400) thay vì (25200, 16)
"""

import time
import cv2
import numpy as np
from numba import njit
from typing import Any, List, Optional, Tuple

from core.model_zoo.detectors.base import BaseDetector
from core.model_zoo.detectors.common.nms import nms
from core.model_zoo.exec_backends.base import BaseDetectorInfer
from logger import logger


@njit(cache=True, fastmath=True)
def xywh2xyxy_v11(x):
    """
    Convert nx5 boxes from [x_center, y_center, w, h, conf] to [x1, y1, x2, y2, conf]
    """
    result = np.empty_like(x)
    result[:, 0] = x[:, 0] - x[:, 2] / 2  # x1 = x_center - w/2
    result[:, 1] = x[:, 1] - x[:, 3] / 2  # y1 = y_center - h/2
    result[:, 2] = x[:, 0] + x[:, 2] / 2  # x2 = x_center + w/2
    result[:, 3] = x[:, 1] + x[:, 3] / 2  # y2 = y_center + h/2
    result[:, 4] = x[:, 4]                 # confidence
    return result


@njit(cache=True, fastmath=True)
def _filter_v11(dets: np.ndarray, threshold: float, nms_threshold: float):
    """
    Filter detections by confidence and apply NMS.
    
    Args:
        dets: (N, 5) array with [x_center, y_center, w, h, conf]
        threshold: confidence threshold
        nms_threshold: NMS IoU threshold
    
    Returns:
        det_out: (M, 5) filtered detections [x1, y1, x2, y2, conf]
    """
    # Filter by confidence
    order = np.where(dets[:, 4] >= threshold)[0]
    dets = dets[order, :]
    
    if len(dets) == 0:
        return np.empty((0, 5), dtype=np.float32)
    
    # Convert to xyxy format
    det_xyxy = xywh2xyxy_v11(dets)
    
    # Apply NMS
    keep = nms(det_xyxy[:, :5], thresh=nms_threshold)
    keep = np.asarray(keep)
    det_out = det_xyxy[keep, :]
    
    return det_out


def generate_pseudo_landmarks(boxes: np.ndarray) -> np.ndarray:
    """
    Generate pseudo 5-point landmarks từ bounding boxes.
    Dùng cho face alignment khi model không có landmarks.
    
    Vị trí ước lượng dựa trên tỷ lệ khuôn mặt tiêu chuẩn:
    - left_eye: (0.3, 0.3) of face box
    - right_eye: (0.7, 0.3) of face box  
    - nose: (0.5, 0.55) of face box
    - left_mouth: (0.35, 0.75) of face box
    - right_mouth: (0.65, 0.75) of face box
    
    Args:
        boxes: (N, 5) array with [x1, y1, x2, y2, conf]
    
    Returns:
        landmarks: (N, 5, 2) pseudo landmarks
    """
    n = boxes.shape[0]
    if n == 0:
        return np.empty((0, 5, 2), dtype=np.float32)
    
    landmarks = np.zeros((n, 5, 2), dtype=np.float32)
    
    for i in range(n):
        x1, y1, x2, y2 = boxes[i, :4]
        w = x2 - x1
        h = y2 - y1
        
        # Left eye
        landmarks[i, 0, 0] = x1 + 0.30 * w
        landmarks[i, 0, 1] = y1 + 0.30 * h
        
        # Right eye
        landmarks[i, 1, 0] = x1 + 0.70 * w
        landmarks[i, 1, 1] = y1 + 0.30 * h
        
        # Nose
        landmarks[i, 2, 0] = x1 + 0.50 * w
        landmarks[i, 2, 1] = y1 + 0.55 * h
        
        # Left mouth
        landmarks[i, 3, 0] = x1 + 0.35 * w
        landmarks[i, 3, 1] = y1 + 0.75 * h
        
        # Right mouth
        landmarks[i, 4, 0] = x1 + 0.65 * w
        landmarks[i, 4, 1] = y1 + 0.75 * h
    
    return landmarks


class YoloV11(BaseDetector):
    """
    YOLOv11-face detector.
    
    Output format: [1, 5, 8400] → transposed to [8400, 5]
    5 values: [x_center, y_center, width, height, confidence]
    
    Note: Không có landmarks - sử dụng pseudo landmarks cho face alignment
    """
    
    def __init__(self, inference_backend: BaseDetectorInfer):
        self.session = inference_backend
        self.nms_threshold = 0.4
        self.out_shapes = None
        self.stream = None
        self.input_ptr = None
        self.use_pseudo_landmarks = True  # Flag cho việc tạo pseudo landmarks
    
    def prepare(self, nms_threshold: float = 0.4, **kwargs) -> None:
        self.nms_threshold = nms_threshold
        self.session.prepare()
        self.out_shapes = self.session.out_shapes
        self.input_shape = self.session.input_shape
        self.infer_shape = self.input_shape
        
        # Check for CUDA stream (TensorRT backend)
        try:
            self.stream = self.session.stream
            self.input_ptr = self.session.input_ptr
        except AttributeError:
            pass
        
        logger.info(f"YOLOv11-face prepared with input shape: {self.input_shape}")
    
    def detect(self, imgs, threshold=0.5):
        """
        Detect faces in images.
        
        Args:
            imgs: Single image or list of images (BGR format)
            threshold: Detection confidence threshold
        
        Returns:
            dets_list: List of detection arrays, each (N, 5) with [x1,y1,x2,y2,conf]
            kpss_list: List of landmark arrays, each (N, 5, 2) - pseudo landmarks
        """
        # Normalize input to batch format
        if isinstance(imgs, list) or isinstance(imgs, tuple):
            if len(imgs) == 1:
                imgs = np.expand_dims(imgs[0], 0)
            else:
                imgs = np.stack(imgs)
        elif len(imgs.shape) == 3:
            imgs = np.expand_dims(imgs, 0)
        
        blob = self._preprocess(imgs)
        net_outs = self._forward(blob)
        dets_list, kpss_list = self._postprocess(net_outs, threshold)
        
        return dets_list, kpss_list
    
    def _preprocess(self, img):
        """Preprocess images for inference."""
        blob = None
        if self.stream:
            # GPU preprocessing (TensorRT)
            self.infer_shape = self._normalize_on_device(
                input=img,
                stream=self.stream,
                out=self.input_ptr
            )
        else:
            # CPU preprocessing (ONNX)
            input_size = tuple(img[0].shape[0:2][::-1])
            blob = cv2.dnn.blobFromImages(
                img, 1.0/255., input_size, 0., swapRB=True
            )
        return blob
    
    def _normalize_on_device(self, input, stream, out):
        """GPU preprocessing using CuPy (for TensorRT backend)."""
        try:
            import cupy as cp
            allocate_place = int(np.prod(input.shape))
            with stream:
                g_img = cp.asarray(input)
                g_img = g_img[..., ::-1]  # BGR → RGB
                g_img = cp.transpose(g_img, (0, 3, 1, 2))  # NHWC → NCHW
                g_img = cp.divide(g_img, 255., dtype=cp.float32)
                out.device[:allocate_place] = g_img.flatten()
            return g_img.shape
        except ImportError:
            logger.warning("CuPy not available, falling back to CPU preprocessing")
            return input.shape
    
    def _forward(self, blob: Optional[np.ndarray]) -> Any:
        """Run inference."""
        t0 = time.time()
        
        if self.stream:
            net_outs = self.session.run(from_device=True, infer_shape=self.infer_shape)
        else:
            net_outs = self.session.run(blob)
        
        t1 = time.time()
        logger.debug(f'YOLOv11 inference cost: {(t1 - t0) * 1000:.3f} ms.')
        return net_outs
    
    def _postprocess(self, net_outs, threshold=0.5):
        """
        Postprocess network outputs.
        
        YOLOv11 output: [1, 5, 8400] 
        → Transpose to [8400, 5] per image
        → Filter by confidence
        → Apply NMS
        → Generate pseudo landmarks
        """
        batch_size = self.infer_shape[0] if hasattr(self, 'infer_shape') else 1
        
        dets_list = []
        kpss_list = []
        
        # net_outs[0] shape: (batch, 5, 8400)
        output = net_outs[0]
        
        for i in range(batch_size):
            # Get output for this image: (5, 8400)
            if len(output.shape) == 3:
                out_i = output[i]  # (5, 8400)
            else:
                out_i = output  # (5, 8400) - single image
            
            # Transpose to (8400, 5) for easier processing
            dets = out_i.T  # (8400, 5)
            
            # Filter and apply NMS
            det_out = _filter_v11(dets, threshold, self.nms_threshold)
            
            # Generate pseudo landmarks
            if self.use_pseudo_landmarks and len(det_out) > 0:
                landmarks = generate_pseudo_landmarks(det_out)
            else:
                landmarks = np.empty((0, 5, 2), dtype=np.float32)
            
            dets_list.append(det_out)
            kpss_list.append(landmarks)
        
        return dets_list, kpss_list


# Test code
if __name__ == "__main__":
    print("YOLOv11-face detector module loaded successfully")
