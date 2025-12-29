import cv2 
import asyncio
import time
from services.ai_service import detect_faces_and_embed
from services.vector_service import search_qdrant
from services.publisher import publisher
from logger import logger

class CameraWorker:
    def __init__(self, camera_id: int, rtsp_url: str):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.is_running = True

        self.last_seen = []
        self.cooldown = 15 # sent same people after 15s

    async def run(self):
        cap = cv2.VideoCapture(self.rtsp_url)

        # Optimize buffer real-time
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        logger.info(f"📹 Camera {self.camera_id} started.")

        frame_count = 0
        SKIP_FRAMES = 5

        while self.is_running:
            success, frame = cap.read()
            if not success:
                logger.warning(f"⚠️ Cam {self.camera_id} lost connection. Retrying...")

                await asyncio.sleep(5)
                cap.open(self.rtsp_url)
                continue
        
            frame_count += 1
            if frame_count % SKIP_FRAMES == 0:
                _, img_encoded = cv2.imendcode('.jpg', frame)

                faces = await detect_faces_and_embed(img_encoded.tobytes())

                for face in faces:
                    qdrant_uuid = await search_qdrant(face["embedding"], threshold=0.6)

                    if qdrant_uuid:
                        now = time.time()
                        
                        last_time = self.last_seen.get(qdrant_uuid, 0)
                        if (now - last_time) > self.cooldown:
                            self.last_seen[qdrant_uuid] = now

                            await publisher.publish_detection(
                                delegate_id=qdrant_uuid,
                                camera_id=self.camera_id,
                                score=face["det_score"]
                            )
                            logger.info(f"✅ Detected {qdrant_uuid} at Cam {self.camera_id}")
            await asyncio.sleep(0.001)
        cap.release()


    