import cv2
import asyncio
import time
import os
from datetime import datetime
from typing import Dict, List, Any, Optional, Set
from concurrent.futures import ThreadPoolExecutor

from services.ai_service import detect_faces_and_embed
from services.vector_service import search_qdrant
from services.publisher import publisher
from logger import logger

io_executor = ThreadPoolExecutor(max_workers=4)
NAME_CACHE: Dict[str, str] = {}
LATEST_MJPEG_FRAMES: Dict[int, bytes] = {}

def resize_image(image, width=None, height=None):
    (h, w) = image.shape[:2]
    if width is None and height is None: return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    return cv2.resize(image, dim, interpolation=cv2.INTER_AREA)

class CameraWorker:
    def __init__(self, camera_id: int, rtsp_url: str):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.is_running = True

        self.stream_fps = 0.0
        self.ai_fps = 0.0

        self.latest_frame: Optional[Any] = None
        self.current_faces: List[Dict[str, Any]] = []
        self.subscribers: Set[asyncio.Queue] = set()

        self.last_seen: Dict[str, float] = {}
        self.cooldown = 15 # sent same people after 15s
        self.skip_frames = 5

    def add_sucscriber(self) -> asyncio.Queue:
        queue = asyncio.Queue(maxsize=5)
        self.subscribers.add(queue)
        return queue
    
    def remove_subscriber(self, queue: asyncio.Queue):
        if queue in self.subscribers:
            self.subscribers.remove(queue)
    
    async def _ai_processing_loop(self):
        logger.info("🧠 AI Processing started for Camera {}".format(self.camera_id))

        while self.is_running:
            if self.latest_frame is None:
                await asyncio.sleep(0.1)
                continue
            
            await asyncio.sleep(0.5)

            start_time = time.time()
            frame_to_proc = self.latest_frame.copy()

            try:
                _, img_encoded = cv2.imencode('.jpg', frame_to_proc, [cv2.IMWRITE_JPEG_QUALITY, 70])
                faces_data = await detect_faces_and_embed(img_encoded.tobytes())

                new_faces = []
                for face in faces_data:
                    qdrant_uuid, similarity = await search_qdrant(face["embedding"], threshold=0.5)

                    name = "Unknown"
                    color = (0, 0, 255)

                    if qdrant_uuid:
                        name = NAME_CACHE.get(qdrant_uuid, "Verified ID: {}".format(qdrant_uuid[:6]))
                        color = (0, 255, 0)

                        now = time.time()
                        if (now - self.last_seen.get(qdrant_uuid, 0)) > self.cooldown:
                            self.last_seen[qdrant_uuid] = now
                            await publisher.publish_detection(
                                delegate_id=qdrant_uuid, 
                                camera_id=self.camera_id, 
                                score=similarity
                            )
                    new_faces.append({
                        "bbox": face["bbox"],
                        "name": name,
                        "color": color
                    })
                self.current_faces = new_faces
                self.ai_fps = 1.0 / (time.time() - start_time)
            except Exception as e:
                logger.error("AI Loop Error Cam {}: {}".format(self.camera_id, e))
            
            await asyncio.sleep(0.1)

    async def run(self):
        options = "|".join([
            "rtsp_transport;tcp",
            "stimeout;5000000",
            "max_delay;500000",
            "probesize;2000000",
            "analyzeduration;2000000",
            "fflags;nobuffer+discardcorrupt",
            "flags;low_delay"
        ])
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options

        # from util.log_util import suppress_stderr

        # with suppress_stderr():
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            logger.error("❌ Failed to open Camera {}".format(self.camera_id))
            return

        ai_task = asyncio.create_task(self._ai_processing_loop())
        loop = asyncio.get_running_loop()

        prev_time = time.time()

        try:
            while self.is_running:
                success, frame = await loop.run_in_executor(io_executor, lambda: cap.read())
                if not success:
                    logger.warning("Cam {} disconnected. Retrying...".format(self.camera_id))
                    break
                self.latest_frame = frame

                faces_to_draw = self.current_faces

                for face in faces_to_draw:
                    x1, y1, x2, y2 = face["bbox"]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), face["color"], 2)
                    cv2.rectangle(frame, (x1, y1 - 20), (x1 + 150, y1), face["color"], -1)
                    cv2.putText(frame, face["name"], (x1 + 5, y1 - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                self._draw_status(frame)

                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                frame_bytes = (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                LATEST_MJPEG_FRAMES[self.camera_id] = frame_bytes

                for queue in list(self.subscribers):
                    if queue.full(): queue.get_nowait()
                    queue.put_nowait(frame_bytes)

                curr_time = time.time()
                self.stream_fps = 1.0 / (curr_time - prev_time)
                prev_time = curr_time

                await asyncio.sleep(0.01)
        finally:
            self.is_running = False
            ai_task.cancel()
            cap.release()
            if self.camera_id in LATEST_MJPEG_FRAMES:
                del LATEST_MJPEG_FRAMES[self.camera_id]
    
    def _draw_status(self, frame):
        cv2.putText(frame, "Stream: {:.1f} FPS".format(self.stream_fps), (10, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "AI Task: {:.1f} FPS".format(self.ai_fps), (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
async def get_video_stream(camera_id: int):
    from services.camera_manager import camera_manager
    active_ids = list(camera_manager.worker_instances.keys())
    logger.info("🔍 Request stream for Cam {}. Active workers: {}".format(camera_id, active_ids))
    worker = camera_manager.worker_instances.get(camera_id)
    if not worker:
        logger.error("No active worker for cam {}".format(camera_id))
        return
    
    queue = worker.add_sucscriber()

    try:
        while True:
            yield await queue.get()
    finally:
        worker.remove_subscriber(queue)


    