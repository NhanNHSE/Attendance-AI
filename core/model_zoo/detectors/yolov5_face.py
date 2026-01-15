import time
import cv2
import numpy as np
from numba import njit
from typing import Any, List, Optional, Tuple

from core.model_zoo.detectors.base import BaseDetector
from core.model_zoo.detectors.common.nms import nms
from core.model_zoo.exec_backends.base import BaseDetectorInfer

from logger import logger

try:
    import cupy as cp
    from cupy.cuda import Stream
except BaseException:
    pass

@njit(cache=True, fastmath=True)
def xywh2xyxy(x):
    # Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
    x[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    x[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    x[:, 2] = x[:, 0] + x[:, 2]  # bottom right x
    x[:, 3] = x[:, 1] + x[:, 3]  # bottom right y
    return x

@njit(cache=True, fastmath=True)
def _filter(dets: np.ndarray, threshold: float, nms_threshold: float):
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

def _normalize_on_device(input: np.ndarray, stream, out: object) -> Tuple[int, int, int, int]:
    """
    Normalize image batch on GPU using inference backend pre-allocated buffers.

    Parameters
    ----------
    input : np.ndarray
        Raw input image batch in HWC format (or NHWC if batch > 1).
        Expected shape: (N, H, W, C), dtype: np.uint8 or np.float32.
        Channel order: BGR (as typically loaded by OpenCV).

    stream : cp.cuda.Stream
        CUDA stream used for synchronized GPU operations during preprocessing.

    out : object
        Inference backend input buffer holder. Must have `.device` attribute,
        which is a preallocated CuPy array in GPU memory to receive flattened image data.

    Returns
    -------
    Tuple[int, int, int, int]
        Shape of the preprocessed image batch: (N, 3, H, W)
    """
    allocate_place: int = int(np.prod(input.shape))
    with stream:
        g_img: cp.ndarray = cp.asarray(input) # copy ảnh sang GPU
        g_img = g_img[..., ::-1]  # BGR → RGB
        g_img = cp.transpose(g_img, (0, 3, 1, 2)) # NHWC → NCHW
        g_img = cp.device(g_img, 255.,dtype=cp.float32)
        out.device[:allocate_place] = g_img.flatten()
    return g_img.shape

class YoloV5(BaseDetector):
    def __init__(self, inference_backend: BaseDetectorInfer):
        self.session = inference_backend
        self.nms_threshold = 0.4
        self.masks = False
        self.out_shapes = None
        self.stream = None
        self.input_ptr = None

    def prepare(self, nms_threshold: float = 0.4, **kwargs) -> None:
        self.nms_threshold =  nms_threshold
        self.session.prepare()
        self.out_shapes = self.session.out_shapes
        self.input_shape = self.session.input_shape
        self.infer_shape = self.input_shape

        # kiem tra xem neu backend cung cap cuda stream

        try:
            self.stream = self.session.stream
            self.input_ptr = self.session.input_ptr
        except BaseException:
            pass
    

    def detect(self, imgs, threshold = 0.5):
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
        blob = None
        if self.stream:
            self.infer_shape = _normalize_on_device(
                input=img,
                stream=self.stream,
                out=self.input_ptr
            )
        else:
            input_size = tuple(img[0].shape[0:2][::-1])
            blob = cv2.dnn.blobFromImages(
                img,1.0/255., input_size, 0., swapRB=True
            )
        return blob
        
    def _forward(self, blob: Optional[np.ndarray]) -> Any:
        """
        Gửi dữ liệu đầu vào đã được tiền xử lý đến backend thực hiện inference.

        Args:
            blob: Ảnh đã được tiền xử lý dưới dạng np.ndarray với shape NCHW (Số lượng, Kênh, Chiều cao, Chiều rộng)
                  hoặc None nếu ảnh đã được xử lý trên GPU (stream là True).

        Returns:
            Kết quả đầu ra từ network sau khi inference. Kiểu dữ liệu có thể là List, Dict hoặc tùy chỉnh.
        """

        t0 = time.time()
        if self.stream:
            net_outs = self.session.run(
                from_device=True, infer_shape=self.infer_shape)
        else:
            net_outs = self.session.run(blob)

        t1: float = time.time()
        logger.debug(f'Inference cost: {(t1 - t0) * 1000:.3f} ms.')
        return net_outs
    

    def _postprocess(self, net_outs, threshold=0.6):
        batch_size = self.infer_shape[0]
        # print(f"batch_size (_postprocess): {batch_size}" )
        # batch_size = 1


        dets_list = []
        kpss_list = []

        for i in range(batch_size):
            dets = net_outs[0][i]
            det_out, lmks = _filter(dets, threshold, self.nms_threshold)
            dets_list.append(det_out)
            kpss_list.append(lmks)

        return dets_list, kpss_list
    

#  python -m app.core.model_zoo.detectors.yolov5_face
# if __name__ == "__main__":
#     from app.core.model_zoo.exec_backends.onnxrt_backend import DetectorInfer
#     detector = DetectorInfer(model=r'D:\SDT_solution\sdt_vision\icare\models\onnx\yolov5l-face\yolov5l-face.onnx')
#     yolo_v5 = YoloV5(inference_backend=detector)
#     yolo_v5.prepare()
#     img = cv2.imread(r'D:\SDT_solution\sdt_vision\icare\anh1.png')
#     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#     resized = cv2.resize(img_rgb, (640, 640))

#     bboxes, landmarks = yolo_v5.detect(resized)

#     boxes = [e[:, 0:4] for e in bboxes]
#     probs = [e[:, 4] for e in bboxes]
#     for i, box in enumerate(boxes[0]):
#         x1, y1, x2, y2 = box.astype(int)
#         conf = probs[0][i]

#         # Vẽ bounding box
#         cv2.rectangle(resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
#         cv2.putText(resized, f"{conf:.2f}", (x1, y1 - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

#     # Hiển thị ảnh kết quả
#     cv2.imshow("Detection", cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()