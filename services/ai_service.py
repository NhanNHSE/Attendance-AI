import cv2
import numpy as np
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional
from core.face_model import FaceAnalysis 
from logger import logger

_FA = None
ai_executor = ThreadPoolExecutor(max_workers=2)

def init_ai_models():
    global _FA
    try:
        _FA = FaceAnalysis(
            det_name='yolov5l-face',   # detector
            rec_name='w600k_r50',         # recognition (ArcFace/Glint)
            ga_name=None,                 # tắt gender/age
            mask_detector=None,           # tắt mask
            max_size=[640, 640],          # resize cho detect
            max_det_batch_size=1,
            max_rec_batch_size=1,
            backend_name='onnx',          # dùng ONNX Runtime
            force_fp16=False,
            triton_uri=None,
            root_dir='./models'           # thư mục chứa model
        )
        logger.info("✅ AI Models loaded successfully.")
        dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
        _FA.get([dummy_image])
        logger.info("🔥 AI Models warmed up and ready!")
    except Exception as e:
        logger.error("❌ Failed to load AI models: {}".format(e))
        _FA = None

init_ai_models()

def _detect_and_embed_sync(image_bytes: bytes) -> List[Dict[str, Any]]:
    try:
        if _FA is None:
            return []
        
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return []
        
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        faces_by_img = _FA.get([img])

        if not faces_by_img or not faces_by_img[0]:
            return []
        
        results = []
        for face in faces_by_img[0]:
            emb = face.get('vec') 
            if emb is None:
                emb = face.get('embedding')
            if emb is None:
                emb = face.get('norm')

            if emb is not None:
                results.append({
                    "bbox": face['bbox'].astype(int).tolist(), 
                    "embedding": emb.tolist(),
                    "det_score": float(face.get('det_score', 0.0))
                })
        return results

    except Exception as e:
        logger.error("AI Sync Error: {}".format(e))
        return []

# def _detect_and_embed_sync(image_bytes: bytes) -> List[Dict[str, Any]]:
#     try:
#         if _FA is None:
#             return []
        
#         nparr = np.frombuffer(image_bytes, np.uint8)
#         img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

#         if img is None:
#             return []
        
#         if len(img.shape) == 2:
#             img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#         elif len(img.shape) == 3 and img.shape[2] == 4:
#             img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
#         elif len(img.shape) == 3 and img.shape[2] == 3:
#             pass
#         else:
#             logger.warning(f"Weird image shape: {img.shape}. AI might fail.")
#             img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

#         faces_by_img = _FA.get([img])

#         if not faces_by_img or not faces_by_img[0]:
#             return []

#         faces = faces_by_img[0]

#         results = []
#         for face in faces:
#             emb = None
#             if 'vec' in face: emb = face['vec'].tolist()
#             elif 'embedding' in face: emb = face['embedding'].tolist()
#             elif 'norm' in face: emb = face['norm'].tolist()
        
#             if emb:
#                 score = face.get('det_score', face.get('prob', 0.0))

#                 results.append({
#                     "bbox": face['bbox'].astype(int).tolist(), 
#                     "embedding": emb,
#                     "det_score": float(face.det_score) if 'det_score' in face else 0.0
#                 })
        
#         return results
#     except Exception as e:
#         logger.error(f"AI Detect Error: {e}")
#         return []
    
async def detect_faces_and_embed(image_bytes: bytes) -> List[Dict[str, Any]]:
    if not image_bytes:
        return []
    
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(ai_executor, _detect_and_embed_sync, image_bytes)

