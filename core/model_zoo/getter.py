import json
import logging
import os
from typing import List

import onnx

from core.model_zoo.face_detectors import yolov5_face, yolov11_face
from core.model_zoo.face_processors import genderage_v1, arcface_mxnet, arcface_torch, adaface, mask_detector

from core.model_zoo.exec_backends import onnxrt_backend as onnx_backend
from core.configs_model import Configs, config
from logger import logger
from core.utils.helpers import prepare_folders
from core.utils.download_google import download_from_gdrive, check_hash
from core.utils.download import download
from core.converters.remove_initializer_from_input import remove_initializer_from_input
from core.converters.reshape_onnx import reshape

from tenacity import retry, wait_exponential, stop_after_attempt, before_sleep_log, retry_if_not_exception_type

func_map = {
    'yolov5_face': yolov5_face,
    'yolov11_face': yolov11_face,  # YOLOv11-face support
    'arcface_mxnet': arcface_mxnet,
    'arcface_torch': arcface_torch,
    'adaface': adaface,
    'mask_detector': mask_detector,
    'genderage_v1': genderage_v1
}


@retry(wait=wait_exponential(min=0.5, max=5), stop=stop_after_attempt(5), reraise=True,
       before_sleep=before_sleep_log(logger, logging.WARNING),
       retry=retry_if_not_exception_type(ValueError))
def download_onnx(src, dst, dl_type='google', md5=None):
    if src not in [None, '']:
        if dl_type == 'google':
            download_from_gdrive(src, dst)
        else:
            download(src, dst)
        hashes_match = check_hash(dst, md5, algo='md5')
        if hashes_match:
            return dst
        else:
            logger.error(f"ONNX model hash mismatch after download")
            raise AssertionError
    else:
        logger.error(f"No download link provided for {dst}")
        raise ValueError

def read_outputs_order(trt_dir):
    """
    Reads the output order from a TRT directory.

    Args:
       trt_dir (str): The directory containing the TRT model.

    Returns:
       List[str]: A list of output names in the correct order.
    """
    outputs = None
    outputs_file = os.path.join(trt_dir, 'output_order.json')
    if os.path.exists(outputs_file):
        with open(outputs_file, mode='r') as fl:
            outputs = json.loads(fl.read())
    return outputs

def prepare_backend(model_name: str, backend_name: str, im_size: List[int] = None,
                    max_batch_size: int = 1,
                    force_fp16: bool = False,
                    download_model: bool = True,
                    config: Configs = config):
    prepare_folders([config.onnx_models_dir, config.trt_engines_dir])
    reshape_allowed = config.models[model_name].get('reshape')
    shape = config.get_shape(model_name)

    if reshape_allowed is True and im_size is not None:
        # Nếu model cho phép reshape và bạn có truyền kích thước ảnh im_size (ví dụ [640, 480]), thì cập nhật shape thành (1, 3, 480, 640) (vì đảo ngược im_size → (H, W)).
        shape = (1, 3) + tuple(im_size)[::-1]
    
    onnx_dir, onnx_path = config.build_model_paths(model_name, 'onnx')
    trt_dir, trt_path = config.build_model_paths(model_name, 'plan')

    onnx_exists = os.path.exists(onnx_path)
    onnx_hash = config.models[model_name].get('md5')
    trt_rebuild_required = False

    if onnx_exists and onnx_hash:
        logger.info(f"Checking model hash...")
        hashes_match = check_hash(onnx_path, onnx_hash, algo='md5')
        if not hashes_match:
            logger.warning('ONNX model hash mismatch, trying to download it again. ')
            onnx_exists = False
            trt_rebuild_required = True

    if not onnx_exists and download_model is True:
        prepare_folders([onnx_dir])
        dl_link = config.get_dl_link(model_name)
        dl_type = config.get_dl_type(model_name)
        if dl_link:
            try:
                download_onnx(dl_link, onnx_path, dl_type, onnx_hash)
            except AssertionError:
                logger.error(
                    f"Model download failed after multiple attempts. "
                    f"Try manually downloading model and placing it to `{onnx_path}`")
                exit(1)
            except Exception as e:
                logger.error(e)
                exit(1)
            remove_initializer_from_input(onnx_path, onnx_path)
        else:
            logger.error("You have requested non standard model, but haven't provided download link or "
                         "ONNX model. Place model to proper folder and change configs.py accordingly.")
            exit(1)

    if backend_name == 'triton':
        return model_name
    
    if backend_name == 'onnx':
        model = onnx.load(onnx_path)
        if reshape_allowed is True:
            logger.info(f'Reshaping ONNX inputs to: {shape}')
            model = reshape(model, h=im_size[1], w=im_size[0]) # reshape self.input_shape của class DetectorInfer
        return model.SerializeToString()

def get_model(model_name: str, backend_name: str, im_size: List[int] = None, max_batch_size: int = 1, force_fp16: bool = False, root_dir: str = "./models",
              download_model: bool = True, triton_uri=None, **kwargs
              ):
    
    backends = {
        'onnx': onnx_backend,
    }

    # Try to import TensorRT backend (only available on Jetson/NVIDIA GPU)
    try:
        from core.model_zoo.exec_backends import tensorrt_backend as trt_backend
        backends['trt'] = trt_backend
        logger.debug("TensorRT backend available")
    except ImportError:
        logger.debug("TensorRT backend not available, using ONNX only")

    if backend_name not in backends:
        logger.error(f"Unknown backend '{backend_name}' specified. Exiting.")
        exit(1)
    
    if model_name not in config.models.keys():
        logger.error(f"Unknown model {model_name} specified."
                     f" Please select one of the following:\n"
                     f"{', '.join(list(config.models.keys()))}")
        exit(1)

    backend = backends[backend_name]

    model_path = prepare_backend(
        model_name=model_name,
        backend_name=backend_name,
        im_size=im_size,
        max_batch_size=max_batch_size,
        config=config,
        force_fp16=force_fp16,
        download_model=download_model
    )

    outputs = config.get_outputs_order(model_name)

    if not outputs and backend_name == 'trt':
        logger.debug(f'No output order provided, for "{model_name}" trying to read it from "output_order.json"')
        trt_dir, trt_path = config.build_model_paths(model_name, 'plan')
        outputs = read_outputs_order(trt_dir)

    func = func_map[config.models[model_name].get('function')]
    model = func(model_path=model_path, backend=backend, outputs=outputs, triton_uri=triton_uri)
    return model

# python -m app.core.model_zoo.getter
if __name__ == "__main__":
    import cv2
    model = get_model(
        model_name="yolov5l-face",
        backend_name="onnx",
        download_model=False,
        im_size=[640, 640]
    )

    model.prepare(nms=0.35)

    img = cv2.imread(r'D:\SDT_solution\sdt_vision\icare\anh1.png')
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(img_rgb, (640, 640))

    bboxes, landmarks = model.detect(resized, threshold=0.6)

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
