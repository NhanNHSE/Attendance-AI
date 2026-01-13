#!/usr/bin/env python3
"""
DeepStream Multi-Camera Stream Manager (Redis Queue Version)
=============================================================
Vai trò: Quản lý và decode nhiều luồng RTSP camera bằng hardware NVDEC,
sau đó đẩy frames vào Redis Queue để AI Worker xử lý.

Platform: Jetson AGX Xavier / JetPack 5.1.3
"""

import sys
import os
import json
import base64

# GStreamer initialization
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

import numpy as np
import cv2
import redis
import requests
import threading
import queue
import time
import signal
from dataclasses import dataclass
from typing import List, Dict, Optional
import logging

from config import (
    REDIS_HOST, REDIS_PORT, REDIS_QUEUE_KEY,
    API_BASE_URL, FRAME_INTERVAL,
    JPEG_QUALITY, MAX_QUEUE_SIZE, STREAM_WIDTH, STREAM_HEIGHT,
    RTSP_LATENCY, DROP_FRAMES, NUM_PUBLISHERS,
    LOG_LEVEL
)

# ============================================
# Logging Setup
# ============================================
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("DeepStream")


# ============================================
# Data Classes
# ============================================
@dataclass
class CameraConfig:
    """Camera configuration"""
    id: int
    name: str
    rtsp_url: str
    meeting_id: int
    is_active: bool = True


@dataclass
class FrameData:
    """Frame to be pushed to Redis"""
    camera_id: int
    meeting_id: int
    frame_bytes: bytes
    timestamp: float
    frame_number: int = 0


# ============================================
# Thread-Safe Frame Queue (Internal)
# ============================================
class InternalQueue:
    """Internal queue between GStreamer and Redis Publisher"""

    def __init__(self, maxsize: int = MAX_QUEUE_SIZE):
        self._queue = queue.Queue(maxsize=maxsize)
        self._dropped = 0

    def put(self, frame: FrameData) -> bool:
        try:
            self._queue.put_nowait(frame)
            return True
        except queue.Full:
            self._dropped += 1
            if self._dropped % 100 == 0:
                logger.warning(f"Internal queue full, dropped {self._dropped} frames")
            return False

    def get(self, timeout: float = 1.0) -> Optional[FrameData]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def qsize(self) -> int:
        return self._queue.qsize()


# Global internal queue
internal_queue = InternalQueue()


# ============================================
# Camera Fetcher
# ============================================
def fetch_cameras_from_api() -> List[CameraConfig]:
    """
    Lấy danh sách cameras.
    Hiện tại hardcode 5 cameras - SỬA RTSP URL THEO CAMERA CỦA BẠN
    """
    
    # ============================================
    # SỬA 5 RTSP URL NÀY THEO CAMERA CỦA BẠN
    # ============================================
    cameras = [
        CameraConfig(
            id=1,
            name="Camera 1",
            rtsp_url="rtsp://admin:admin@192.168.1.15:554/stream1",
            meeting_id=1
        ),
        CameraConfig(
            id=2,
            name="Camera 2",
            rtsp_url="rtsp://admin:admin@192.168.1.16:554/stream1",
            meeting_id=1
        ),
        CameraConfig(
            id=3,
            name="Camera 3",
            rtsp_url="rtsp://admin:admin@192.168.1.12:554/stream1",
            meeting_id=1
        ),
        CameraConfig(
            id=4,
            name="Camera 4",
            rtsp_url="rtsp://admin:admin@192.168.1.9:554/stream1",
            meeting_id=1
        ),
        CameraConfig(
            id=5,
            name="Camera 5",
            rtsp_url="rtsp://admin:admin@192.168.1.12:554/stream1",
            meeting_id=1
        ),
    ]
    
    logger.info(f"Loaded {len(cameras)} cameras (hardcoded)")
    return cameras


# ============================================
# GStreamer Pipeline
# ============================================
class GStreamerPipeline:
    """Single camera GStreamer pipeline with hardware decoding"""

    def __init__(self, camera: CameraConfig):
        self.camera = camera
        self.pipeline: Optional[Gst.Pipeline] = None
        self.frame_count = 0
        self.is_running = False
        self._error_count = 0

    def _build_pipeline(self) -> Gst.Pipeline:
        codec = "h264"
        if "h265" in self.camera.rtsp_url.lower():
            codec = "h265"

        depay = "rtph264depay" if codec == "h264" else "rtph265depay"
        parse = "h264parse" if codec == "h264" else "h265parse"

        pipeline_str = f"""
            rtspsrc location="{self.camera.rtsp_url}" 
                    latency={RTSP_LATENCY} 
                    protocols=tcp 
                    retry=5
                    timeout=5000000 !
            {depay} !
            {parse} !
            nvv4l2decoder enable-max-performance=true !
            nvvidconv !
            video/x-raw,format=BGRx,width={STREAM_WIDTH},height={STREAM_HEIGHT} !
            videoconvert !
            video/x-raw,format=BGR !
            appsink name=sink_{self.camera.id} 
                    emit-signals=true 
                    max-buffers=2 
                    drop={"true" if DROP_FRAMES else "false"}
                    sync=false
        """

        return Gst.parse_launch(pipeline_str)

    def _on_new_sample(self, sink) -> Gst.FlowReturn:
        sample = sink.emit("pull-sample")
        if not sample:
            return Gst.FlowReturn.OK

        self.frame_count += 1

        if self.frame_count % FRAME_INTERVAL != 0:
            return Gst.FlowReturn.OK

        buf = sample.get_buffer()
        caps = sample.get_caps()

        if not buf or not caps:
            return Gst.FlowReturn.OK

        struct = caps.get_structure(0)
        width = struct.get_value("width")
        height = struct.get_value("height")

        success, map_info = buf.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.OK

        try:
            frame = np.ndarray(
                shape=(height, width, 3),
                dtype=np.uint8,
                buffer=map_info.data
            ).copy()

            encode_params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            success, encoded = cv2.imencode('.jpg', frame, encode_params)

            if success:
                frame_data = FrameData(
                    camera_id=self.camera.id,
                    meeting_id=self.camera.meeting_id,
                    frame_bytes=encoded.tobytes(),
                    timestamp=time.time(),
                    frame_number=self.frame_count
                )
                internal_queue.put(frame_data)

        except Exception as e:
            logger.error(f"Frame error (Camera {self.camera.id}): {e}")
        finally:
            buf.unmap(map_info)

        return Gst.FlowReturn.OK

    def _on_bus_message(self, bus, message) -> bool:
        msg_type = message.type

        if msg_type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            logger.error(f"Camera {self.camera.id} error: {err.message}")
            self._error_count += 1
            if self._error_count >= 3:
                self.stop()

        elif msg_type == Gst.MessageType.EOS:
            logger.info(f"Camera {self.camera.id} EOS")
            self.stop()

        return True

    def start(self) -> bool:
        try:
            self.pipeline = self._build_pipeline()
            
            appsink = self.pipeline.get_by_name(f"sink_{self.camera.id}")
            if appsink:
                appsink.connect("new-sample", self._on_new_sample)

            bus = self.pipeline.get_bus()
            bus.add_signal_watch()
            bus.connect("message", self._on_bus_message)

            ret = self.pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                return False

            self.is_running = True
            logger.info(f"✅ Started camera {self.camera.id}: {self.camera.name}")
            return True

        except Exception as e:
            logger.error(f"Failed to start camera {self.camera.id}: {e}")
            return False

    def stop(self):
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
            self.is_running = False


# ============================================
# Redis Publisher
# ============================================
class RedisPublisher(threading.Thread):
    """Publisher thread that pushes frames to Redis Queue"""

    def __init__(self, publisher_id: int):
        super().__init__(daemon=True, name=f"RedisPublisher-{publisher_id}")
        self.publisher_id = publisher_id
        self.running = True
        self._redis: Optional[redis.Redis] = None
        self._published = 0
        self._failed = 0

    def _connect_redis(self) -> bool:
        try:
            self._redis = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                db=0,
                socket_timeout=5,
                socket_connect_timeout=5
            )
            self._redis.ping()
            logger.info(f"Publisher {self.publisher_id} connected to Redis")
            return True
        except Exception as e:
            logger.error(f"Redis connection failed: {e}")
            return False

    def run(self):
        if not self._connect_redis():
            return

        logger.info(f"Redis Publisher {self.publisher_id} started")

        while self.running:
            frame_data = internal_queue.get(timeout=1.0)
            if frame_data is None:
                continue

            self._publish_frame(frame_data)

    def _publish_frame(self, frame_data: FrameData):
        """Push frame to Redis queue"""
        try:
            # Serialize frame data
            payload = {
                "camera_id": frame_data.camera_id,
                "meeting_id": frame_data.meeting_id,
                "timestamp": frame_data.timestamp,
                "frame_b64": base64.b64encode(frame_data.frame_bytes).decode('utf-8')
            }

            # LPUSH to Redis list (queue)
            self._redis.lpush(REDIS_QUEUE_KEY, json.dumps(payload))
            self._published += 1

            if self._published % 100 == 0:
                queue_len = self._redis.llen(REDIS_QUEUE_KEY)
                logger.debug(f"Published {self._published} frames, queue size: {queue_len}")

        except redis.RedisError as e:
            self._failed += 1
            logger.error(f"Redis publish error: {e}")
            # Try reconnect
            self._connect_redis()
        except Exception as e:
            self._failed += 1
            logger.error(f"Publish error: {e}")

    def stop(self):
        self.running = False

    def get_stats(self) -> Dict:
        return {"published": self._published, "failed": self._failed}


# ============================================
# DeepStream Manager
# ============================================
class DeepStreamManager:
    """Manages multiple camera pipelines"""

    def __init__(self):
        Gst.init(None)
        self.pipelines: Dict[int, GStreamerPipeline] = {}
        self.cameras: List[CameraConfig] = []

    def load_cameras(self) -> bool:
        self.cameras = fetch_cameras_from_api()
        return len(self.cameras) > 0

    def start_all(self) -> bool:
        started = 0
        for camera in self.cameras:
            pipeline = GStreamerPipeline(camera)
            if pipeline.start():
                self.pipelines[camera.id] = pipeline
                started += 1

        logger.info(f"Started {started}/{len(self.cameras)} cameras")
        return started > 0

    def stop_all(self):
        for pipeline in self.pipelines.values():
            pipeline.stop()
        self.pipelines.clear()

    def get_stats(self) -> Dict:
        return {
            "total_cameras": len(self.cameras),
            "active_cameras": sum(1 for p in self.pipelines.values() if p.is_running),
            "internal_queue": internal_queue.qsize(),
            "total_frames": sum(p.frame_count for p in self.pipelines.values())
        }


# ============================================
# Main Application
# ============================================
class StreamManagerApp:
    def __init__(self):
        self.manager = DeepStreamManager()
        self.publishers: List[RedisPublisher] = []
        self.main_loop: Optional[GLib.MainLoop] = None
        self._shutdown = False

    def _signal_handler(self, signum, frame):
        logger.info("Shutdown signal received...")
        self._shutdown = True
        if self.main_loop:
            self.main_loop.quit()

    def _print_stats(self):
        if self._shutdown:
            return False

        stats = self.manager.get_stats()
        pub_stats = {"published": 0, "failed": 0}
        for p in self.publishers:
            ps = p.get_stats()
            pub_stats["published"] += ps["published"]
            pub_stats["failed"] += ps["failed"]

        # Get Redis queue length
        try:
            r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT)
            redis_len = r.llen(REDIS_QUEUE_KEY)
        except:
            redis_len = "N/A"

        logger.info(
            f"📊 Cameras={stats['active_cameras']}/{stats['total_cameras']} | "
            f"Frames={stats['total_frames']} | "
            f"Published={pub_stats['published']} | "
            f"Redis Queue={redis_len}"
        )

        return True

    def run(self):
        logger.info("=" * 60)
        logger.info("   DeepStream Stream Manager (Redis Queue)")
        logger.info("   Platform: Jetson AGX Xavier")
        logger.info("=" * 60)

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # Wait for Redis
        logger.info(f"Connecting to Redis at {REDIS_HOST}:{REDIS_PORT}...")
        for i in range(30):
            try:
                r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT)
                r.ping()
                logger.info("✅ Redis connected")
                break
            except:
                time.sleep(1)
        else:
            logger.error("❌ Cannot connect to Redis")
            return 1

        # Load cameras
        logger.info("Loading cameras from API...")
        for i in range(12):  # Wait up to 2 minutes for API
            if self.manager.load_cameras():
                break
            logger.warning("No cameras found, retrying in 10s...")
            time.sleep(10)
        else:
            logger.error("No cameras available. Exiting.")
            return 1

        # Start Redis publishers
        logger.info(f"Starting {NUM_PUBLISHERS} Redis publishers...")
        for i in range(NUM_PUBLISHERS):
            pub = RedisPublisher(i)
            pub.start()
            self.publishers.append(pub)

        # Start camera pipelines
        if not self.manager.start_all():
            logger.error("Failed to start cameras")
            return 1

        # Stats timer
        GLib.timeout_add_seconds(30, self._print_stats)

        # Run main loop
        self.main_loop = GLib.MainLoop()
        logger.info("🎬 DeepStream running. Frames → Redis Queue")

        try:
            self.main_loop.run()
        finally:
            self._cleanup()

        return 0

    def _cleanup(self):
        logger.info("Cleaning up...")
        for pub in self.publishers:
            pub.stop()
        for pub in self.publishers:
            pub.join(timeout=2)
        self.manager.stop_all()
        logger.info("Shutdown complete.")


def main():
    app = StreamManagerApp()
    sys.exit(app.run())


if __name__ == "__main__":
    main()
