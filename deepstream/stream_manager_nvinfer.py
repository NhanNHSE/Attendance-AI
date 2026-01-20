#!/usr/bin/env python3
"""
DeepStream Stream Manager with nvinfer (YOLOv11n-face)
======================================================
Pipeline: RTSP → nvdec → nvinfer (YOLO detection) → probe → Redis

Platform: Jetson AGX Xavier / JetPack 5.1.3
Model: YOLOv11n-face (TensorRT)

Features:
- Dynamic camera loading from API
- Hardware-accelerated decoding (NVDEC)
- nvinfer-based face detection (TensorRT)
- Custom probe to extract face crops
- Redis queue for recognition service
"""

import sys
import os
import json
import base64
import time
import threading
import queue
import signal
import asyncio
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import logging

# GStreamer initialization
import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstRtspServer', '1.0')
from gi.repository import Gst, GLib, GObject, GstRtspServer

import numpy as np
import cv2
import redis
import requests

# Configuration
from config import (
    REDIS_HOST, REDIS_PORT, REDIS_QUEUE_KEY,
    API_BASE_URL, FRAME_INTERVAL,
    JPEG_QUALITY, MAX_QUEUE_SIZE, STREAM_WIDTH, STREAM_HEIGHT,
    RTSP_LATENCY, DROP_FRAMES, NUM_PUBLISHERS,
    LOG_LEVEL
)

# DeepStream Python bindings
try:
    import pyds
    PYDS_AVAILABLE = True
except ImportError:
    PYDS_AVAILABLE = False
    print("WARNING: pyds not available. Install DeepStream Python bindings.")

# ============================================
# Logging Setup
# ============================================
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("DeepStream-nvinfer")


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
class DetectedFace:
    """Detected face from nvinfer"""
    camera_id: int
    meeting_id: int
    bbox: tuple  # (x1, y1, x2, y2)
    confidence: float
    face_crop: bytes  # JPEG encoded face crop
    full_frame: Optional[bytes] = None  # Full frame for evidence
    timestamp: float = field(default_factory=time.time)


# ============================================
# Camera Manager
# ============================================
class CameraManager:
    """Dynamic camera management with API fetching"""
    
    def __init__(self, api_base_url: str, config_file: str = "cameras.json"):
        self.api_base_url = api_base_url
        self.config_file = config_file
        self.cameras: Dict[int, CameraConfig] = {}
        self._lock = threading.Lock()
    
    def load_cameras(self) -> List[CameraConfig]:
        """Load cameras from API with fallback to config file"""
        cameras = []
        
        # Try API first
        try:
            cameras = self._fetch_from_api()
            logger.info(f"✅ Loaded {len(cameras)} cameras from API")
        except Exception as e:
            logger.warning(f"⚠️ API fetch failed: {e}")
            
            # Fallback to local config
            try:
                cameras = self._load_from_file()
                logger.info(f"✅ Loaded {len(cameras)} cameras from config file")
            except Exception as e2:
                logger.error(f"❌ Config file load failed: {e2}")
        
        with self._lock:
            self.cameras = {c.id: c for c in cameras}
        
        return cameras
    
    def _fetch_from_api(self) -> List[CameraConfig]:
        """Fetch cameras from API"""
        url = f"{self.api_base_url}/api/v1/cameras/streams"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        cameras = []
        
        for item in data:
            cameras.append(CameraConfig(
                id=item["id"],
                name=item.get("name", f"Camera {item['id']}"),
                rtsp_url=item["rtsp_url"],
                meeting_id=item.get("meeting_id", 1),
                is_active=item.get("is_active", True)
            ))
        
        return cameras
    
    def _load_from_file(self) -> List[CameraConfig]:
        """Load cameras from local config file"""
        config_path = os.path.join(os.path.dirname(__file__), self.config_file)
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            data = json.load(f)
        
        cameras = []
        for item in data.get("cameras", []):
            cameras.append(CameraConfig(
                id=item["id"],
                name=item.get("name", f"Camera {item['id']}"),
                rtsp_url=item["rtsp_url"],
                meeting_id=item.get("meeting_id", 1),
                is_active=item.get("is_active", True)
            ))
        
        return cameras
    
    def get_camera(self, camera_id: int) -> Optional[CameraConfig]:
        """Get camera by ID"""
        with self._lock:
            return self.cameras.get(camera_id)
    
    def get_all_cameras(self) -> List[CameraConfig]:
        """Get all cameras"""
        with self._lock:
            return list(self.cameras.values())


# ============================================
# Internal Queue
# ============================================
class DetectionQueue:
    """Queue for detected faces"""
    
    def __init__(self, maxsize: int = MAX_QUEUE_SIZE):
        self._queue = queue.Queue(maxsize=maxsize)
        self._dropped = 0
    
    def put(self, face: DetectedFace) -> bool:
        try:
            self._queue.put_nowait(face)
            return True
        except queue.Full:
            self._dropped += 1
            if self._dropped % 100 == 0:
                logger.warning(f"Queue full, dropped {self._dropped} detections")
            return False
    
    def get(self, timeout: float = 1.0) -> Optional[DetectedFace]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def qsize(self) -> int:
        return self._queue.qsize()


detection_queue = DetectionQueue()


# ============================================
# nvinfer Probe Callback
# ============================================
def osd_sink_pad_buffer_probe(pad, info, u_data):
    """
    Probe function to extract detection results from nvinfer.
    Called for each frame after inference.
    """
    if not PYDS_AVAILABLE:
        return Gst.PadProbeReturn.OK
    
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK
    
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    if not batch_meta:
        return Gst.PadProbeReturn.OK
    
    l_frame = batch_meta.frame_meta_list
    camera_manager = u_data.get('camera_manager')
    
    frame_count = 0
    total_objects = 0
    
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break
        
        frame_count += 1
        
        # Get source ID (camera index)
        source_id = frame_meta.source_id
        camera = camera_manager.get_camera(source_id + 1) if camera_manager else None
        
        if not camera:
            camera_id = source_id + 1
            meeting_id = 1
        else:
            camera_id = camera.id
            meeting_id = camera.meeting_id
        
        # Get frame dimensions
        frame_width = frame_meta.source_frame_width
        frame_height = frame_meta.source_frame_height
        
        # Count objects in this frame
        num_objects = frame_meta.num_obj_meta
        total_objects += num_objects
        
        # Iterate through detected objects
        l_obj = frame_meta.obj_meta_list
        
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # Check if it's a face (class_id = 0)
            if obj_meta.class_id == 0:
                # Handle confidence - may be -1 if not set properly
                confidence = obj_meta.confidence
                if confidence < 0:
                    confidence = 0.0  # Default if not set
                rect = obj_meta.rect_params
                
                # Get bounding box
                x1 = int(rect.left)
                y1 = int(rect.top)
                x2 = int(rect.left + rect.width)
                y2 = int(rect.top + rect.height)
                
                # Extract face crop (need to access frame data)
                # Note: This requires nvbufsurface access
                face_crop = extract_face_crop(gst_buffer, frame_meta, x1, y1, x2, y2)
                
                if face_crop is not None:
                    detected_face = DetectedFace(
                        camera_id=camera_id,
                        meeting_id=meeting_id,
                        bbox=(x1, y1, x2, y2),
                        confidence=confidence,
                        face_crop=face_crop
                    )
                    detection_queue.put(detected_face)
            
            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
    
    # Log every 30 frames for debug
    import random
    if random.random() < 0.03:  # ~3% of frames
        logger.info(f"📊 Probe: frames={frame_count}, objects={total_objects}, queue={detection_queue.qsize()}")
    
    return Gst.PadProbeReturn.OK


def extract_face_crop(gst_buffer, frame_meta, x1, y1, x2, y2) -> Optional[bytes]:
    """
    Extract face crop from NvBufSurface.
    Returns JPEG encoded face image.
    """
    if not PYDS_AVAILABLE:
        return None
    
    try:
        # Get CUDA buffer surface
        n_frame = pyds.get_nvds_buf_surface(hash(gst_buffer), frame_meta.batch_id)
        
        if n_frame is None:
            logger.debug(f"NvBufSurface access failed for batch_id={frame_meta.batch_id}")
            return None
        
        # Convert to numpy array
        frame_image = np.array(n_frame, copy=True, order='C')
        
        # Ensure valid crop coordinates
        h, w = frame_image.shape[:2]
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(x1+1, min(x2, w))
        y2 = max(y1+1, min(y2, h))
        
        # Crop face
        face = frame_image[y1:y2, x1:x2]
        
        if face.size == 0:
            return None
        
        # Resize to standard size for recognition (112x112)
        face_resized = cv2.resize(face, (112, 112))
        
        # Encode as JPEG
        _, encoded = cv2.imencode('.jpg', face_resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        return encoded.tobytes()
        
    except Exception as e:
        logger.warning(f"Face crop extraction error (batch_id={frame_meta.batch_id}): {e}")
        return None


# ============================================
# Redis Publisher
# ============================================
class RedisPublisher(threading.Thread):
    """Publisher thread that pushes detected faces to Redis"""
    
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
            detected_face = detection_queue.get(timeout=1.0)
            if detected_face is None:
                continue
            
            self._publish_face(detected_face)
    
    def _publish_face(self, face: DetectedFace):
        """Push detected face to Redis queue"""
        try:
            payload = {
                "camera_id": face.camera_id,
                "meeting_id": face.meeting_id,
                "bbox": face.bbox,
                "confidence": face.confidence,
                "timestamp": face.timestamp,
                "face_b64": base64.b64encode(face.face_crop).decode('utf-8'),
                "pre_detected": True  # Flag indicating face already detected
            }
            
            json_data = json.dumps(payload)
            self._redis.lpush(REDIS_QUEUE_KEY, json_data)
            self._published += 1
            
            if self._published % 100 == 0:
                logger.debug(f"Publisher {self.publisher_id}: published {self._published}")
                
        except redis.RedisError as e:
            self._failed += 1
            if self._failed % 10 == 0:
                logger.error(f"Redis publish failed ({self._failed}): {e}")
        except Exception as e:
            logger.error(f"Publish error: {e}")
    
    def stop(self):
        """Stop the publisher thread gracefully"""
        self.running = False
    
    def join_graceful(self, timeout: float = 5.0):
        """Wait for thread to finish gracefully"""
        self.stop()
        self.join(timeout=timeout)
        if self.is_alive():
            logger.warning(f"Publisher {self.publisher_id} did not stop gracefully")


# ============================================
# DeepStream nvinfer Pipeline
# ============================================
class DeepStreamNvinferPipeline:
    """
    Multi-source DeepStream pipeline with nvinfer for face detection.
    
    Pipeline structure:
    [source0] → [nvstreammux] → [nvinfer] → [nvvidconv] → [nvosd] → [probe] → [fakesink]
    [source1] ↗
    [source2] ↗
    ...
    """
    
    def __init__(self, cameras: List[CameraConfig], camera_manager: CameraManager):
        self.cameras = cameras
        self.camera_manager = camera_manager
        self.pipeline: Optional[Gst.Pipeline] = None
        self.loop: Optional[GLib.MainLoop] = None
        self.is_running = False
        
        # nvinfer config
        self.nvinfer_config = os.path.join(
            os.path.dirname(__file__),
            "nvinfer/config_infer_primary_yolov11.txt"
        )
    
    def _create_element(self, element_type: str, name: str) -> Gst.Element:
        """Create a GStreamer element"""
        element = Gst.ElementFactory.make(element_type, name)
        if not element:
            raise RuntimeError(f"Failed to create element: {element_type}")
        return element
    
    def build_pipeline(self):
        """Build the multi-source DeepStream pipeline"""
        logger.info("Building DeepStream nvinfer pipeline...")
        
        Gst.init(None)
        
        self.pipeline = Gst.Pipeline.new("deepstream-nvinfer")
        
        # Create streammux
        streammux = self._create_element("nvstreammux", "stream-muxer")
        streammux.set_property("batch-size", len(self.cameras))
        streammux.set_property("width", STREAM_WIDTH)
        streammux.set_property("height", STREAM_HEIGHT)
        streammux.set_property("batched-push-timeout", 40000)  # 40ms
        streammux.set_property("live-source", 1)
        self.pipeline.add(streammux)
        
        # Create sources for each camera
        for idx, camera in enumerate(self.cameras):
            source_bin = self._create_source_bin(idx, camera)
            if source_bin:
                self.pipeline.add(source_bin)
                
                # Link to streammux
                srcpad = source_bin.get_static_pad("src")
                sinkpad = streammux.get_request_pad(f"sink_{idx}")
                
                if srcpad and sinkpad:
                    srcpad.link(sinkpad)
                    logger.info(f"✅ Added camera {camera.id}: {camera.name}")
        
        # Create nvinfer for face detection
        pgie = self._create_element("nvinfer", "primary-inference")
        pgie.set_property("config-file-path", self.nvinfer_config)
        self.pipeline.add(pgie)
        
        # Create nvvideoconvert (trước OSD)
        nvvidconv = self._create_element("nvvideoconvert", "convertor")
        nvvidconv.set_property("nvbuf-memory-type", 0)  # NVBUF_MEM_DEFAULT
        self.pipeline.add(nvvidconv)
        
        # Create OSD (for visualization)
        nvosd = self._create_element("nvdsosd", "onscreendisplay")
        nvosd.set_property("process-mode", 2)  # GPU mode thay vì CPU
        nvosd.set_property("display-text", 0)  # Tắt text để giảm processing
        self.pipeline.add(nvosd)
        
        # ============================================================
        # RTSP Output Pipeline (Best Practices từ NVIDIA)
        # ============================================================
        
        # Converter sau OSD để chuyển đổi format
        converter_postosd = self._create_element("nvvideoconvert", "convertor-postosd")
        converter_postosd.set_property("nvbuf-memory-type", 0)  # NVBUF_MEM_DEFAULT
        self.pipeline.add(converter_postosd)
        
        # Caps filter để ép format I420 (yêu cầu bởi nvv4l2h264enc)
        capsfilter = self._create_element("capsfilter", "capsfilter")
        caps = Gst.Caps.from_string("video/x-raw(memory:NVMM), format=I420")
        capsfilter.set_property("caps", caps)
        self.pipeline.add(capsfilter)
        
        # Hardware H264 Encoder
        encoder = self._create_element("nvv4l2h264enc", "encoder")
        encoder.set_property("bitrate", 2000000)  # 2 Mbps - giảm để ổn định
        encoder.set_property("preset-level", 1)   # UltraFast
        encoder.set_property("insert-sps-pps", True)
        encoder.set_property("iframeinterval", 30)
        self.pipeline.add(encoder)
        
        # RTP Payloader
        rtppay = self._create_element("rtph264pay", "rtppay")
        rtppay.set_property("config-interval", 1)
        self.pipeline.add(rtppay)
        
        # UDP Sink for RTSP Server
        udpsink = self._create_element("udpsink", "udpsink")
        udpsink.set_property("host", "224.224.255.255")
        udpsink.set_property("port", 5400)
        udpsink.set_property("sync", 0)
        udpsink.set_property("async", 0)
        udpsink.set_property("qos", 0)
        self.pipeline.add(udpsink)
        
        # ============================================================
        # Link Pipeline
        # streammux → pgie → nvvidconv → nvosd → converter_postosd → caps → encoder → rtppay → udpsink
        # ============================================================
        streammux.link(pgie)
        pgie.link(nvvidconv)
        nvvidconv.link(nvosd)
        nvosd.link(converter_postosd)
        converter_postosd.link(capsfilter)
        capsfilter.link(encoder)
        encoder.link(rtppay)
        rtppay.link(udpsink)
        
        # Add probe to nvinfer src pad (after detection)
        pgie_src_pad = pgie.get_static_pad("src")
        if pgie_src_pad:
            pgie_src_pad.add_probe(
                Gst.PadProbeType.BUFFER,
                osd_sink_pad_buffer_probe,
                {"camera_manager": self.camera_manager}
            )
        
        # ============================================================
        # RTSP Server Integration
        # ============================================================
        self._start_rtsp_server()
        
        logger.info("✅ Pipeline built with RTSP output on rtsp://localhost:8554/ds-output")
    
    def _start_rtsp_server(self):
        """Start RTSP server to serve the encoded stream"""
        try:
            server = GstRtspServer.RTSPServer.new()
            server.props.service = "8554"
            server.attach(None)
            
            factory = GstRtspServer.RTSPMediaFactory.new()
            factory.set_launch(
                '( udpsrc name=pay0 port=5400 buffer-size=524288 '
                'caps="application/x-rtp, media=video, clock-rate=90000, '
                'encoding-name=(string)H264, payload=96" )'
            )
            factory.set_shared(True)
            server.get_mount_points().add_factory("/ds-output", factory)
            
            logger.info("✅ RTSP Server started on port 8554")
        except Exception as e:
            logger.warning(f"⚠️ Could not start RTSP server: {e}")
    
    def _create_source_bin(self, index: int, camera: CameraConfig) -> Optional[Gst.Bin]:
        """Create a source bin for an RTSP camera"""
        bin_name = f"source-bin-{index}"
        source_bin = Gst.Bin.new(bin_name)
        
        # Detect codec
        codec = "h264"
        if "h265" in camera.rtsp_url.lower():
            codec = "h265"
        
        depay = "rtph264depay" if codec == "h264" else "rtph265depay"
        parse = "h264parse" if codec == "h264" else "h265parse"
        
        # Create elements
        uri_decode = self._create_element("rtspsrc", f"uri-decode-{index}")
        uri_decode.set_property("location", camera.rtsp_url)
        uri_decode.set_property("latency", RTSP_LATENCY)
        uri_decode.set_property("protocols", "tcp")
        uri_decode.set_property("retry", 5)
        
        depayloader = self._create_element(depay, f"depay-{index}")
        parser = self._create_element(parse, f"parse-{index}")
        decoder = self._create_element("nvv4l2decoder", f"decoder-{index}")
        decoder.set_property("enable-max-performance", True)
        
        # Add to bin
        for elem in [uri_decode, depayloader, parser, decoder]:
            source_bin.add(elem)
        
        # Link depay → parse → decode
        depayloader.link(parser)
        parser.link(decoder)
        
        # Connect rtspsrc pad-added signal
        def on_pad_added(src, pad, depay=depayloader):
            if pad.get_current_caps().get_structure(0).get_name().startswith("application/x-rtp"):
                pad.link(depay.get_static_pad("sink"))
        
        uri_decode.connect("pad-added", on_pad_added)
        
        # Create ghost pad
        decoder_src_pad = decoder.get_static_pad("src")
        ghost_pad = Gst.GhostPad.new("src", decoder_src_pad)
        source_bin.add_pad(ghost_pad)
        
        return source_bin
    
    def _on_bus_message(self, bus, message):
        """Handle bus messages"""
        msg_type = message.type
        
        if msg_type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            logger.error(f"Pipeline error: {err.message}")
            logger.debug(f"Debug: {debug}")
            self.stop()
            
        elif msg_type == Gst.MessageType.WARNING:
            warn, debug = message.parse_warning()
            logger.warning(f"Pipeline warning: {warn.message}")
            
        elif msg_type == Gst.MessageType.EOS:
            logger.info("End of stream")
            self.stop()
            
        elif msg_type == Gst.MessageType.STATE_CHANGED:
            if message.src == self.pipeline:
                old, new, pending = message.parse_state_changed()
                logger.debug(f"Pipeline state: {old.value_nick} → {new.value_nick}")
        
        return True
    
    def start(self):
        """Start the pipeline"""
        if not self.pipeline:
            self.build_pipeline()
        
        # Set up bus
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)
        
        # Start pipeline
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            logger.error("Failed to start pipeline")
            return False
        
        self.is_running = True
        logger.info("🚀 Pipeline started")
        
        # Run main loop
        self.loop = GLib.MainLoop()
        try:
            self.loop.run()
        except KeyboardInterrupt:
            pass
        
        return True
    
    def stop(self):
        """Stop the pipeline"""
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
        if self.loop:
            self.loop.quit()
        self.is_running = False
        logger.info("Pipeline stopped")


# ============================================
# Main Application
# ============================================
class DeepStreamApp:
    """Main application orchestrator"""
    
    def __init__(self):
        self.camera_manager = CameraManager(API_BASE_URL)
        self.pipeline: Optional[DeepStreamNvinferPipeline] = None
        self.publishers: List[RedisPublisher] = []
    
    def run(self):
        logger.info("=" * 60)
        logger.info("   DeepStream nvinfer Stream Manager")
        logger.info("   YOLOv11n-face Detection Pipeline")
        logger.info("=" * 60)
        
        # Load cameras
        cameras = self.camera_manager.load_cameras()
        
        if not cameras:
            logger.error("No cameras found!")
            return
        
        logger.info(f"Loaded {len(cameras)} cameras")
        
        # Start Redis publishers
        logger.info(f"Starting {NUM_PUBLISHERS} Redis publishers...")
        for i in range(NUM_PUBLISHERS):
            pub = RedisPublisher(i)
            pub.start()
            self.publishers.append(pub)
        
        # Build and start pipeline
        self.pipeline = DeepStreamNvinferPipeline(cameras, self.camera_manager)
        
        try:
            self.pipeline.start()
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.stop()
    
    def stop(self):
        logger.info("Shutting down...")
        
        if self.pipeline:
            self.pipeline.stop()
        
        # Gracefully stop all publishers
        for pub in self.publishers:
            pub.join_graceful(timeout=5.0)
        
        logger.info("Shutdown complete")


# ============================================
# Entry Point
# ============================================
if __name__ == "__main__":
    # Handle signals
    def signal_handler(sig, frame):
        logger.info("Signal received, shutting down...")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Run application
    app = DeepStreamApp()
    app.run()
