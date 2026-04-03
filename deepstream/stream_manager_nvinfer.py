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
import math
import base64
import time
import threading
import queue
import signal
import asyncio
import ctypes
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
    LOG_LEVEL, DEBUG_MODE, METRICS_LOG_INTERVAL,
    TRACK_UPDATE_INTERVAL, TRACK_STALE_TIMEOUT,
    PROBE_LATENCY_THRESHOLD_MS, print_config_summary
)

# Metrics & Debug
from metrics import (
    metrics, state_logger, DebugTimer,
    log_detection, log_error, format_bbox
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
    """Detected face from nvinfer+sgie with tracking info"""
    camera_id: int
    meeting_id: int
    bbox: tuple  # (x1, y1, x2, y2)
    confidence: float
    embedding: Optional[List[float]] = None  # 512-dim embedding from sgie
    track_id: int = 0  # Tracking ID from nvtracker
    is_new_track: bool = True  # True if this is a newly detected track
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
        # HARDCODED FOR DEBUGGING: Always load from file
        logger.info(f"[DEBUG] Forcing load from local file: {self.config_file}")
        cameras = self._load_from_file()
        logger.info(f"[OK] Loaded {len(cameras)} cameras from config file")
        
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
# Embedding Extraction from sgie Tensor Meta
# ============================================
def extract_embedding_from_obj(obj_meta) -> Optional[List[float]]:
    """
    Extract 512-dim embedding from sgie's output tensor meta.
    sgie must have output-tensor-meta=1 in config.
    """
    try:
        l_user = obj_meta.obj_user_meta_list
        while l_user is not None:
            try:
                user_meta = pyds.NvDsUserMeta.cast(l_user.data)
            except StopIteration:
                break
            
            if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                
                # Get first output layer (512-dim embedding)
                layer = pyds.get_nvds_LayerInfo(tensor_meta, 0)
                ptr = ctypes.cast(pyds.get_ptr(layer.buffer), ctypes.POINTER(ctypes.c_float))
                embedding = np.ctypeslib.as_array(ptr, shape=(512,)).copy()
                
                # L2 normalize (same as registration path)
                emb_norm = np.linalg.norm(embedding)
                if emb_norm > 0:
                    embedding = embedding / emb_norm
                
                return embedding.tolist()
            
            try:
                l_user = l_user.next
            except StopIteration:
                break
    except Exception as e:
        logger.debug(f"Embedding extraction error: {e}")
    
    return None


# ============================================
# Probe Callback (after sgie)
# ============================================
def osd_sink_pad_buffer_probe(pad, info, u_data):
    """
    Probe function to extract embeddings from sgie output.
    Called for each frame after sgie (w600k_r50) inference.
    
    Reads 512-dim embedding directly from GPU tensor meta
    instead of cropping face + JPEG encoding.
    """
    if not PYDS_AVAILABLE:
        return Gst.PadProbeReturn.OK
    
    # Log progress every 100 frames
    frame_count_metric = metrics.get_counter('total_frames')
    if frame_count_metric > 0 and frame_count_metric % 100 == 0:
        logger.info(f"[PROGRESS] Processed {frame_count_metric} frames, "
                  f"queue size: {detection_queue.qsize()}")

    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK
    
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    if not batch_meta:
        return Gst.PadProbeReturn.OK
    
    l_frame = batch_meta.frame_meta_list
    camera_manager = u_data.get('camera_manager')
    track_update_interval = u_data.get('track_update_interval', 10.0)
    last_track_update = u_data.get('last_track_update', {})
    
    frame_count = 0
    total_objects = 0
    new_tracks = 0
    updated_tracks = 0
    skipped_tracks = 0
    embedding_ok = 0
    embedding_fail = 0
    current_time = time.time()
    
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
        
        # Count objects in this frame
        num_objects = frame_meta.num_obj_meta
        total_objects += num_objects
        
        # Iterate through tracked objects
        l_obj = frame_meta.obj_meta_list
        
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # Check if it's a face (class_id = 0)
            if obj_meta.class_id == 0:
                # Get track ID from nvtracker
                track_id = obj_meta.object_id
                
                # Create unique key for track (camera + track_id)
                track_key = (camera_id, track_id)
                
                # Determine if this track should be processed
                last_update = last_track_update.get(track_key, 0)
                time_since_update = current_time - last_update
                
                is_new_track = (last_update == 0)
                should_update = is_new_track or (time_since_update >= track_update_interval)
                
                if should_update:
                    # Handle confidence
                    confidence = obj_meta.confidence
                    if confidence < 0:
                        confidence = obj_meta.tracker_confidence if hasattr(obj_meta, 'tracker_confidence') else 0.0
                    
                    rect = obj_meta.rect_params
                    x1 = int(rect.left)
                    y1 = int(rect.top)
                    x2 = int(rect.left + rect.width)
                    y2 = int(rect.top + rect.height)
                    
                    # Extract embedding from sgie tensor output (zero-copy from GPU)
                    embedding = extract_embedding_from_obj(obj_meta)
                    
                    if embedding is not None:
                        detected_face = DetectedFace(
                            camera_id=camera_id,
                            meeting_id=meeting_id,
                            bbox=(x1, y1, x2, y2),
                            confidence=confidence,
                            embedding=embedding,
                            track_id=track_id,
                            is_new_track=is_new_track
                        )
                        detection_queue.put(detected_face)
                        
                        # Update last track time
                        last_track_update[track_key] = current_time
                        
                        if is_new_track:
                            new_tracks += 1
                        else:
                            updated_tracks += 1
                        embedding_ok += 1
                    else:
                        embedding_fail += 1
                else:
                    skipped_tracks += 1
            
            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
    
    # Clean up old tracks
    stale_keys = [k for k, v in last_track_update.items() if current_time - v > TRACK_STALE_TIMEOUT]
    for key in stale_keys:
        del last_track_update[key]
    
    # Update metrics
    metrics.increment('total_frames', frame_count)
    metrics.increment('total_detections', total_objects)
    metrics.increment('total_new_tracks', new_tracks)
    metrics.increment('total_updated_tracks', updated_tracks)
    metrics.increment('total_skipped_tracks', skipped_tracks)
    metrics.set_gauge('active_tracks', len(last_track_update))
    metrics.set_gauge('queue_size', detection_queue.qsize())
    metrics.tick('detection')
    
    # Periodic metrics logging
    state_logger.maybe_log()
    
    # Log only when there are new or updated tracks
    if DEBUG_MODE or new_tracks > 0 or updated_tracks > 0:
        logger.info(
            f"[STATS] Probe: frames={frame_count}, objects={total_objects}, "
            f"new={new_tracks}, updated={updated_tracks}, skipped={skipped_tracks}, "
            f"emb_ok={embedding_ok}, emb_fail={embedding_fail}, "
            f"queue={detection_queue.qsize()}, active_tracks={len(last_track_update)}"
        )
    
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
        
        # Ensure valid crop coordinates with padding for better recognition
        h, w = frame_image.shape[:2]
        
        # Add 10% padding around face for better embedding quality
        face_h = y2 - y1
        face_w = x2 - x1
        pad_h = int(face_h * 0.1)
        pad_w = int(face_w * 0.1)
        
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)
        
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
        """Push detected face embedding to Redis queue"""
        try:
            payload = {
                "camera_id": face.camera_id,
                "meeting_id": face.meeting_id,
                "bbox": face.bbox,
                "confidence": face.confidence,
                "timestamp": face.timestamp,
                "embedding": face.embedding,  # 512-dim vector (2KB vs 10-20KB JPEG)
                "track_id": face.track_id,
                "is_new_track": face.is_new_track
            }
            
            json_data = json.dumps(payload)
            self._redis.lpush(REDIS_QUEUE_KEY, json_data)
            self._published += 1
            
            # Update metrics
            metrics.increment('total_published')
            metrics.tick('publish')
            
            # Debug logging for new tracks
            if DEBUG_MODE or face.is_new_track:
                log_detection(
                    face.camera_id, face.track_id, face.bbox,
                    face.confidence, face.is_new_track
                )
                
        except redis.RedisError as e:
            self._failed += 1
            metrics.increment('total_errors')
            if self._failed % 10 == 0:
                log_error('RedisPublisher', e, {'publisher_id': self.publisher_id})
        except Exception as e:
            metrics.increment('total_errors')
            log_error('RedisPublisher', e)
    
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
        
        # nvtracker config
        self.tracker_config = os.path.join(
            os.path.dirname(__file__),
            "nvinfer/tracker_config.txt"
        )
        
        # Track update interval (seconds) - how often to re-embed tracked faces
        self.track_update_interval = 10.0
        self._last_track_update: Dict[int, float] = {}  # track_id -> last_update_time
    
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
                    ret = srcpad.link(sinkpad)
                    if ret == Gst.PadLinkReturn.OK:
                        logger.info(f"[OK] Camera {camera.id} ({camera.name}) linked to streammux sink_{idx}")
                    else:
                        logger.error(f"[ERROR] Camera {camera.id} link FAILED: {ret}")
                else:
                    logger.error(f"[ERROR] Camera {camera.id}: srcpad={srcpad}, sinkpad={sinkpad}")
        
        # Create nvinfer for face detection (primary)
        pgie = self._create_element("nvinfer", "primary-inference")
        pgie.set_property("config-file-path", self.nvinfer_config)
        self.pipeline.add(pgie)
        
        # ============================================================
        # nvtracker - Multi-Object Tracking (NvDCF)
        # ============================================================
        tracker = self._create_element("nvtracker", "tracker")
        tracker.set_property("ll-lib-file", "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so")
        tracker.set_property("ll-config-file", os.path.join(os.path.dirname(__file__), "nvinfer/config_tracker_NvDCF_perf.yml"))
        tracker.set_property("tracker-width", 640)
        tracker.set_property("tracker-height", 480)
        tracker.set_property("gpu-id", 0)
        tracker.set_property("display-tracking-id", 1)
        self.pipeline.add(tracker)
        logger.info("[OK] nvtracker (NvDCF) added for multi-object tracking")
        
        # ============================================================
        # sgie - Secondary Inference: w600k_r50 Face Recognition
        # ============================================================
        sgie_config = os.path.join(
            os.path.dirname(__file__),
            "nvinfer/config_infer_secondary_w600k.txt"
        )
        sgie = self._create_element("nvinfer", "secondary-inference")
        sgie.set_property("config-file-path", sgie_config)
        self.pipeline.add(sgie)
        logger.info("[OK] sgie (w600k_r50) added for face recognition")
        
        # ============================================================
        # Video Converter (To RGBA for OSD)
        # ============================================================
        nvvidconv = self._create_element("nvvideoconvert", "convertor")
        self.pipeline.add(nvvidconv)

        # Force RGBA for OSD
        caps_rgba = self._create_element("capsfilter", "caps-rgba")
        caps_rgba.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA"))
        self.pipeline.add(caps_rgba)
        
        # ============================================================
        # Tiler (Composite streams into 2x2 grid)
        # ============================================================
        tiler = self._create_element("nvmultistreamtiler", "tiler")
        tiler_rows = 2
        tiler_cols = 2
        tiler.set_property("rows", tiler_rows)
        tiler.set_property("columns", tiler_cols)
        tiler.set_property("width", 1920)
        tiler.set_property("height", 1080)
        tiler.set_property("gpu-id", 0)
        self.pipeline.add(tiler)
        logger.info(f"[OK] Added tiler ({tiler_rows}x{tiler_cols} @ 1920x1080)")
        
        # ============================================================
        # OSD - On Screen Display (vẽ bounding boxes)
        # ============================================================
        nvosd = self._create_element("nvdsosd", "onscreendisplay")
        nvosd.set_property("process-mode", 2)  # GPU mode
        nvosd.set_property("display-text", 0)  # Tắt text
        self.pipeline.add(nvosd)
        
        # ============================================================
        # RTSP Output Pipeline
        # ============================================================
        converter_postosd = self._create_element("nvvideoconvert", "convertor-postosd")
        self.pipeline.add(converter_postosd)
        
        caps = self._create_element("capsfilter", "capsfilter")
        caps.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=I420"))
        self.pipeline.add(caps)
        
        encoder = self._create_element("nvv4l2h264enc", "encoder")
        encoder.set_property("bitrate", 4000000)
        self.pipeline.add(encoder)
        
        rtppay = self._create_element("rtph264pay", "rtppay")
        rtppay.set_property("config-interval", 1)
        self.pipeline.add(rtppay)
        
        udpsink = self._create_element("udpsink", "udpsink")
        udpsink.set_property("host", "127.0.0.1")
        udpsink.set_property("port", 5400)
        udpsink.set_property("sync", 0)
        udpsink.set_property("async", 0)
        udpsink.set_property("buffer-size", 5242880)
        self.pipeline.add(udpsink)
        
        # ============================================================
        # Link Pipeline: pgie → tracker → sgie → conv → tiler → osd
        # ============================================================
        streammux.link(pgie)
        pgie.link(tracker)
        tracker.link(sgie)
        sgie.link(nvvidconv)
        nvvidconv.link(caps_rgba)
        caps_rgba.link(tiler)
        tiler.link(nvosd)
        nvosd.link(converter_postosd)
        converter_postosd.link(caps)
        caps.link(encoder)
        encoder.link(rtppay)
        rtppay.link(udpsink)
        
        # DEBUG: Add probe after streammux to verify frames are being muxed
        def debug_mux_probe(pad, info):
            logger.debug("[DEBUG] Frame passed through STREAMMUX!")
            return Gst.PadProbeReturn.OK
        
        mux_src_pad = streammux.get_static_pad("src")
        if mux_src_pad:
            mux_src_pad.add_probe(Gst.PadProbeType.BUFFER, debug_mux_probe)
            logger.info("[DEBUG] Probe attached to streammux src pad")
        
        # DEBUG: Add probe after nvinfer to verify inference is working
        def debug_infer_probe(pad, info):
            logger.debug("[DEBUG] Frame passed through NVINFER!")
            return Gst.PadProbeReturn.OK
        
        pgie_src_pad = pgie.get_static_pad("src")
        if pgie_src_pad:
            pgie_src_pad.add_probe(Gst.PadProbeType.BUFFER, debug_infer_probe)
            logger.info("[DEBUG] Probe attached to nvinfer src pad")
        
        # Add probe to tiler sink pad (where format is RGBA and frames are still separate)
        tiler_sink_pad = tiler.get_static_pad("sink")
        if tiler_sink_pad:
            tiler_sink_pad.add_probe(
                Gst.PadProbeType.BUFFER,
                osd_sink_pad_buffer_probe,
                {
                    "camera_manager": self.camera_manager,
                    "track_update_interval": self.track_update_interval,
                    "last_track_update": self._last_track_update
                }
            )
            logger.info("[OK] Probe attached to tiler sink pad (RGBA/Batch) for face extraction")
        
        # Start RTSP Server
        self._start_rtsp_server()
        
        logger.info("[OK] Pipeline built with RTSP output: rtsp://localhost:8554/ds-output")
    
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
            
            logger.info("[OK] RTSP Server started on port 8554")
        except Exception as e:
            logger.warning(f"[WARNING] Could not start RTSP server: {e}")
    
    def _create_source_bin(self, index: int, camera: CameraConfig) -> Optional[Gst.Bin]:
        """Create a robust source bin: uridecodebin -> nvvideoconvert -> capsfilter"""
        logger.info(f"[CAMERA-{index}] Creating source bin...")
        logger.info(f"  URL: {camera.rtsp_url}")
        
        bin_name = f"source-bin-{index}"
        source_bin = Gst.Bin.new(bin_name)
        
        # 1. URI Decode Bin
        uri_decode = self._create_element("uridecodebin", f"uri-decode-{index}")
        uri_decode.set_property("uri", camera.rtsp_url)
        
        # Configure internal rtspsrc to force TCP
        def on_source_setup(element, source):
            if source.get_factory().get_name() == "rtspsrc":
                source.set_property("protocols", 4) # TCP
                source.set_property("latency", RTSP_LATENCY)
                source.set_property("drop-on-latency", True)
        
        uri_decode.connect("source-setup", on_source_setup)
        
        # 2. Converter & Caps (To ensure NVMM memory for nvstreammux)
        nvvidconv = self._create_element("nvvideoconvert", f"nvvidconv-{index}")
        capsfilt = self._create_element("capsfilter", f"capsfilt-{index}")
        caps = Gst.Caps.from_string("video/x-raw(memory:NVMM)")
        capsfilt.set_property("caps", caps)
        
        source_bin.add(uri_decode)
        source_bin.add(nvvidconv)
        source_bin.add(capsfilt)
        
        # Link: nvvidconv -> capsfilt
        nvvidconv.link(capsfilt)
        
        # Create ghost pad for the BIN from capsfilter src
        # We do this upfront? No, capsfilter src is static.
        bin_pad = capsfilt.get_static_pad("src")
        if not bin_pad:
            logger.error(f"[CAMERA-{index}] Failed to get capsfilter src pad")
            return None
            
        ghost_pad = Gst.GhostPad.new("src", bin_pad)
        source_bin.add_pad(ghost_pad)
        
        # DEBUG: Add probe to verify frames are flowing through source bin
        def debug_src_probe(pad, info, idx=index):
            logger.debug(f"[CAMERA-{idx}] Frame passing through source bin!")
            return Gst.PadProbeReturn.OK
        bin_pad.add_probe(Gst.PadProbeType.BUFFER, debug_src_probe)
        
        # Dynamic Link: uridecodebin -> nvvidconv
        def on_pad_added(src, pad, target=nvvidconv):
            name = pad.get_name()
            logger.info(f"[CAMERA-{index}] uridecodebin pad added: {name}")
            
            # Check caps
            caps = pad.get_current_caps()
            if not caps: return
            media_type = caps.get_structure(0).get_name()
            
            if media_type.startswith("video"):
                # Link to nvvideoconvert sink
                sink_pad = target.get_static_pad("sink")
                if sink_pad.is_linked():
                    return # Already linked
                
                ret = pad.link(sink_pad)
                if ret == Gst.PadLinkReturn.OK:
                    logger.info(f"[CAMERA-{index}] ✓ Linked video pad to converter")
                    metrics.increment(f'camera_{index}_connected')
                else:
                    logger.error(f"[CAMERA-{index}] ✗ Failed to link pad: {ret}")

        uri_decode.connect("pad-added", on_pad_added)
        
        return source_bin
    
    def _on_bus_message(self, bus, message):
        """Handle bus messages"""
        msg_type = message.type
        
        if msg_type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            src_name = message.src.get_name() if message.src else "unknown"
            logger.error(f"Pipeline error from '{src_name}': {err.message}")
            logger.debug(f"Debug: {debug}")
            
            # Check if error is from a source bin (camera disconnect)
            # Don't stop entire pipeline for camera disconnects
            if any(keyword in src_name for keyword in ["source", "uridecodebin", "rtspsrc", "src_"]):
                logger.warning(f"[CAMERA] Source '{src_name}' disconnected. Pipeline continues with other cameras.")
                logger.warning(f"[CAMERA] Camera may reconnect automatically via uridecodebin.")
            else:
                # Fatal error from core pipeline element
                logger.error(f"[FATAL] Pipeline element '{src_name}' failed. Stopping pipeline.")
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
        """Start the pipeline with health monitoring"""
        if not self.pipeline:
            self.build_pipeline()
        
        # Set up bus
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)
        
        # Start pipeline
        logger.info("[PIPELINE] Setting state to PLAYING...")
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            logger.error("[PIPELINE] ✗ Failed to start pipeline")
            return False
        
        self.is_running = True
        logger.info("[PIPELINE] ✓ State changed to PLAYING")

        # Health check timer
        last_frame_count = [0]  # Use list to allow modification in closure
        
        def check_pipeline_health():
            if not self.is_running:
                return False  # Stop timer
            
            frame_count = metrics.get_counter('total_frames')
            detection_count = metrics.get_counter('total_detections')
            queue_size = detection_queue.qsize()
            
            # Calculate FPS
            frames_delta = frame_count - last_frame_count[0]
            fps = frames_delta / 10.0  # 10 second interval
            last_frame_count[0] = frame_count
            
            logger.info(
                f"[HEALTH] Frames: {frame_count} (+{frames_delta}/10s = {fps:.1f} fps), "
                f"Detections: {detection_count}, Queue: {queue_size}"
            )
            
            # Warning if no frames processed
            if frame_count == 0:
                logger.warning("[HEALTH] ⚠ No frames processed yet! Check camera connection.")
            
            return True  # Continue timer
        
        # Check health mỗi 10 giây
        GLib.timeout_add_seconds(10, check_pipeline_health)
        logger.info("[PIPELINE] Health monitor started (10s interval)")
        
        # Run main loop
        logger.info("[PIPELINE] Starting main loop...")
        logger.info("=" * 70)
        logger.info("Pipeline is RUNNING. Press Ctrl+C to stop.")
        logger.info("Monitor RTSP output: ffplay rtsp://localhost:8554/ds-output")
        logger.info("=" * 70)
        
        self.loop = GLib.MainLoop()
        try:
            self.loop.run()
        except KeyboardInterrupt:
            logger.info("\n[PIPELINE] Interrupted by user (Ctrl+C)")
        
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
        logger.info("   YOLOv11n-face Detection + nvtracker Pipeline")
        logger.info("=" * 60)
        
        # Print configuration summary
        print_config_summary()
        
        # Load cameras
        cameras = self.camera_manager.load_cameras()
        
        if not cameras:
            logger.error("No cameras found!")
            return
        
        logger.info(f"[OK] Loaded {len(cameras)} cameras")
        metrics.set_gauge('active_cameras', len(cameras))
        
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
        
        # Log final metrics summary
        logger.info("[STATS] Final Metrics Summary:")
        metrics.log_summary(logging.INFO)
        
        if self.pipeline:
            self.pipeline.stop()
        
        # Gracefully stop all publishers
        for pub in self.publishers:
            pub.join_graceful(timeout=5.0)
        
        logger.info("[OK] Shutdown complete")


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
