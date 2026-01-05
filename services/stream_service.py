import cv2 
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any
from services.ai_service import detect_faces_and_embed
from services.vector_service import search_qdrant
from services.publisher import publisher
from logger import logger

io_executor = ThreadPoolExecutor(max_workers=4)
latest_frames: Dict[int, bytes] = {}

class CameraWorker:
    def __init__(self, camera_id: int, rtsp_url: str):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.is_running = True

        self.last_seen: Dict[str, float] = {}
        self.cooldown = 15 # sent same people after 15s
        self.skip_frames = 5

    async def run(self):
        import os
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        loop = asyncio.get_running_loop()
        logger.info("📹 Camera {} started with RTSP: {}".format(self.camera_id, self.rtsp_url))

        frame_count = 0

        while self.is_running:
            try:
                success, frame = await loop.run_in_executor(io_executor, cap.read)

                if not success:
                    logger.warning(f"⚠️ Cam {self.camera_id} lost connection. Retrying...")

                    await asyncio.sleep(5)
                    cap.open(self.rtsp_url)
                    continue
                    
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                latest_frames[self.camera_id] = buffer.tobytes()

                frame_count += 1
                if frame_count % self.skip_frames == 0:

                    faces = await detect_faces_and_embed(latest_frames[self.camera_id])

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
                                logger.info("✅ Published: {} at Cam {}".format(qdrant_uuid, self.camera_id))
                await asyncio.sleep(0.01)
            except Exception as e:
                logger.error("🔥 Error in CameraWorker {}: {}".format(self.camera_id, e))
                await asyncio.sleep(1)
        cap.release()
        if self.camera_id in latest_frames:
            del latest_frames[self.camera_id]
    
async def get_video_stream(camera_id: int):
    logger.info(f"📡 Client bắt đầu xem stream cam {camera_id}")
    while True:
        frame_bytes = latest_frames.get(camera_id)
        if frame_bytes:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            logger.warning(f"⚠️ No frame bytes in buffer for cam {camera_id}")
        await asyncio.sleep(0.05)


    