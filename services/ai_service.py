import cv2
import numpy as np
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional
from core.face_model import FaceAnalysis 
from logger import logger

class AIInferenceEngine:
    def __init__(self):
        self.model = None
        self._lock = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AI_Inference")

    def init_models(self):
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

            self.model = _FA
        except Exception as e:
            logger.error(f"❌ Failed to load AI models: {e}")
            self.model = None

    async def _run_in_thread(self, func, *args):
        if not self.model:
            logger.error("AI Model is not initialized!")
            return []
        
        if self._lock is None:
            self._lock = asyncio.Lock()

        try:
            async with self._lock:
                loop = asyncio.get_running_loop()
                return await asyncio.wait_for(
                    loop.run_in_executor(self.executor, func, self.model, *args),
                    timeout=10.0 
                )
        except asyncio.TimeoutError:
            logger.error("⏰ AI Inference Timeout! Một tác vụ AI đã bị treo quá 10s.")
            return []
        except Exception as e:
            logger.error(f"💥 Inference Engine Error: {e}")
            return []
        
    async def detect_faces_and_embed(self, image_bytes: bytes) -> List[Dict[str, Any]]:
        if not image_bytes: return []
        return await self._run_in_thread(self._detect_and_embed_sync, image_bytes)
    
    async def detect_faces_only(self, image_bytes: bytes) -> List[Dict[str, Any]]:
        if not image_bytes: return []
        return await self._run_in_thread(self._detect_only_sync, image_bytes)
    
    @staticmethod
    def _detect_and_embed_sync(model: FaceAnalysis, image_bytes: bytes) -> List[Dict[str, Any]]:
        try:
            if model is None:
                return []
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return []
            
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            faces_by_img = model.get([img])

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
    
    @staticmethod
    def _detect_only_sync(model: FaceAnalysis, image_bytes: bytes) -> List[Dict[str, Any]]:
        try:
            if model is None:
                return []
            
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is None: return []

            faces_by_img = model.get(
                [img],
                extract_embedding=False,
                extract_ga=False,
                detect_masks=False
            )

            if not faces_by_img or not faces_by_img[0]:
                return []
            
            return [{"bbox": face['bbox'].tolist()} for face in faces_by_img[0]]
        
        except Exception as e:
            logger.error("❌ Detect error: {}".format(e))
            return []

engine = AIInferenceEngine()

async def detect_faces_and_embed(image_bytes: bytes) -> List[Dict[str, Any]]:
    return await engine.detect_faces_and_embed(image_bytes)
    
async def detect_faces_only(image_bytes: bytes) -> List[Dict[str, Any]]:
    return await engine.detect_faces_only(image_bytes)