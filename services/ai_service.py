from util.security import decrypt_password
from schemas.resource_schema import CameraBase

import cv2
import numpy as np
import asyncio
from typing import List, Optional, Dict, Any 
from core.face_model import FaceAnalysis 
from logger import logger

try:
    _FA = FaceAnalysis(
        det_name='yolov11n-face',     # YOLOv11n-face detector (nhẹ hơn, nhanh hơn)
        rec_name='w600k_r50',         # recognition (ArcFace/Glint)
        ga_name=None,                 # tắt gender/age
        mask_detector=None,           # tắt mask
        max_size=[640, 640],          # resize cho detect
        max_det_batch_size=1,
        max_rec_batch_size=1,
        backend_name='onnx',          # dùng ONNX Runtime (có thể đổi sang 'trt' trên Jetson)
        force_fp16=False,
        triton_uri=None,
        root_dir='./models'           # thư mục chứa model
    )

    logger.info("Custom FaceAnalysis models loaded successfully.")
    
    # Warm-up model
    logger.info("🔥 Warming up AI models...")
    dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)

    _FA.get(
        images=[dummy_image], 
        extract_embedding=True,
        limit_faces=1, 
        threshold=0.1 
    )
    
    logger.info("✅ AI Models warmed up and ready!")

except Exception as e:
    logger.error(f"Failed to load FaceAnalysis models: {e}")
    _FA = None

def _extract_embedding_sync(image_bytes: bytes) -> List[float]:
    try:
        if _FA is None:
            return []
        
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return []

        faces = _FA.get(
            images=[img],             
            extract_embedding=True,   
            extract_ga=False,         
            detect_masks=False,       
            return_face_data=False,   
            threshold=0.6,            
            min_face_size=0,          
            limit_faces=1             
        )

        if not faces or not faces[0]:
            return []
        
        face = faces[0][0]

        if 'vec' in face:
            return face['vec'].tolist()
        if 'embedding' in face:
            return face['embedding'].tolist()
        if 'norm' in face:
            return face['norm'].tolist()
        
        return []
    except Exception as e:
        logger.error(f"🔥 Error inside AI Worker: {e}", exc_info=True)
        return []

async def get_face_embedding_from_image(image_bytes: bytes) -> Optional[List[float]]:
    # Offload all CPU load to ThreadPoolExecutor.
    if not image_bytes:
        return []
    
    loop = asyncio.get_running_loop()

    try:
        embedding = await loop.run_in_executor(
            None,
            _extract_embedding_sync,
            image_bytes
        )

        return embedding
    except Exception as e:
        logger.error(f"Failed to execute AI task in thread: {e}")
        return []

async def connect_to_camera_stream(camera: CameraBase):
    real_password = decrypt_password(camera.encrypted_password)
    full_rtsp_url = f"rtsp://{camera.username}:{real_password}@{camera.ip_address}:554/stream1"

    return full_rtsp_url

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
        elif len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif len(img.shape) == 3 and img.shape[2] == 3:
            pass
        else:
            logger.warning(f"Weird image shape: {img.shape}. AI might fail.")
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        faces_by_img = _FA.get([img])

        if not faces_by_img or not faces_by_img[0]:
            return []

        faces = faces_by_img[0]

        results = []
        for face in faces:
            emb = None
            if 'vec' in face: emb = face['vec'].tolist()
            elif 'embedding' in face: emb = face['embedding'].tolist()
            elif 'norm' in face: emb = face['norm'].tolist()
        
            if emb:
                score = face.get('det_score', face.get('prob', 0.0))

                results.append({
                    "bbox": face['bbox'].astype(int).tolist(), 
                    "embedding": emb,
                    "det_score": float(face.det_score) if 'det_score' in face else 0.0
                })
        
        return results
    except Exception as e:
        logger.error(f"AI Detect Error: {e}")
        return []
    
async def detect_faces_and_embed(image_bytes: bytes) -> List[Dict[str, Any]]:
    if not image_bytes:
        return []
    
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _detect_and_embed_sync, image_bytes)

