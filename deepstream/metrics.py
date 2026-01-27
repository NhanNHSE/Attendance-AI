"""
DeepStream Metrics & Debug Module
==================================
Centralized metrics collection and debugging utilities for iCare AI Edge.

Usage:
    from metrics import Metrics, DebugTimer, log_pipeline_state
    
    metrics = Metrics()
    metrics.increment('detections')
    metrics.set_gauge('queue_size', 50)
    
    with DebugTimer('face_extraction'):
        # ... expensive operation
        pass
"""

import time
import threading
import logging
import traceback
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from collections import deque
import json

logger = logging.getLogger("DeepStream-Metrics")


# ============================================
# Performance Metrics
# ============================================
@dataclass
class PipelineMetrics:
    """Real-time pipeline performance metrics"""
    
    # Counters
    total_frames: int = 0
    total_detections: int = 0
    total_new_tracks: int = 0
    total_updated_tracks: int = 0
    total_skipped_tracks: int = 0
    total_published: int = 0
    total_errors: int = 0
    
    # Gauges
    active_tracks: int = 0
    queue_size: int = 0
    active_cameras: int = 0
    
    # Timing (ms)
    last_probe_latency_ms: float = 0.0
    avg_probe_latency_ms: float = 0.0
    last_publish_latency_ms: float = 0.0
    
    # FPS
    detection_fps: float = 0.0
    publish_fps: float = 0.0
    
    # Timestamps
    start_time: float = field(default_factory=time.time)
    last_update: float = field(default_factory=time.time)


class Metrics:
    """Thread-safe metrics collector"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Singleton pattern"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        self._metrics = PipelineMetrics()
        self._lock = threading.Lock()
        self._latency_window = deque(maxlen=100)  # Last 100 samples
        self._fps_counter = {'detection': 0, 'publish': 0}
        self._fps_last_reset = time.time()
    
    def increment(self, name: str, value: int = 1):
        """Increment a counter metric"""
        with self._lock:
            current = getattr(self._metrics, name, 0)
            setattr(self._metrics, name, current + value)
            self._metrics.last_update = time.time()
    
    def set_gauge(self, name: str, value: Any):
        """Set a gauge metric"""
        with self._lock:
            setattr(self._metrics, name, value)
            self._metrics.last_update = time.time()

    def get_counter(self, name: str) -> int:
        """Get current value of a counter"""
        with self._lock:
            return getattr(self._metrics, name, 0)
    
    def record_latency(self, name: str, latency_ms: float):
        """Record latency measurement"""
        with self._lock:
            setattr(self._metrics, f'last_{name}_latency_ms', latency_ms)
            self._latency_window.append(latency_ms)
            if self._latency_window:
                avg = sum(self._latency_window) / len(self._latency_window)
                setattr(self._metrics, f'avg_{name}_latency_ms', avg)
    
    def tick(self, counter: str):
        """Tick FPS counter"""
        with self._lock:
            self._fps_counter[counter] = self._fps_counter.get(counter, 0) + 1
            
            # Calculate FPS every second
            now = time.time()
            elapsed = now - self._fps_last_reset
            if elapsed >= 1.0:
                for key, count in self._fps_counter.items():
                    fps = count / elapsed
                    setattr(self._metrics, f'{key}_fps', round(fps, 1))
                    self._fps_counter[key] = 0
                self._fps_last_reset = now
    
    def get_snapshot(self) -> Dict[str, Any]:
        """Get current metrics snapshot"""
        with self._lock:
            snapshot = {
                'counters': {
                    'total_frames': self._metrics.total_frames,
                    'total_detections': self._metrics.total_detections,
                    'total_new_tracks': self._metrics.total_new_tracks,
                    'total_updated_tracks': self._metrics.total_updated_tracks,
                    'total_skipped_tracks': self._metrics.total_skipped_tracks,
                    'total_published': self._metrics.total_published,
                    'total_errors': self._metrics.total_errors,
                },
                'gauges': {
                    'active_tracks': self._metrics.active_tracks,
                    'queue_size': self._metrics.queue_size,
                    'active_cameras': self._metrics.active_cameras,
                },
                'timing': {
                    'probe_latency_ms': round(self._metrics.last_probe_latency_ms, 2),
                    'avg_probe_latency_ms': round(self._metrics.avg_probe_latency_ms, 2),
                    'publish_latency_ms': round(self._metrics.last_publish_latency_ms, 2),
                },
                'fps': {
                    'detection': self._metrics.detection_fps,
                    'publish': self._metrics.publish_fps,
                },
                'uptime_seconds': round(time.time() - self._metrics.start_time, 1),
            }
            return snapshot
    
    def log_summary(self, level: int = logging.INFO):
        """Log metrics summary"""
        snapshot = self.get_snapshot()
        uptime = snapshot['uptime_seconds']
        
        summary = (
            f"[METRICS] Summary (uptime: {uptime:.0f}s)\n"
            f"  Frames: {snapshot['counters']['total_frames']} | "
            f"Detections: {snapshot['counters']['total_detections']} | "
            f"Published: {snapshot['counters']['total_published']}\n"
            f"  Tracks: new={snapshot['counters']['total_new_tracks']}, "
            f"updated={snapshot['counters']['total_updated_tracks']}, "
            f"skipped={snapshot['counters']['total_skipped_tracks']}\n"
            f"  Active: tracks={snapshot['gauges']['active_tracks']}, "
            f"queue={snapshot['gauges']['queue_size']}\n"
            f"  FPS: detection={snapshot['fps']['detection']}, "
            f"publish={snapshot['fps']['publish']}\n"
            f"  Latency: probe={snapshot['timing']['avg_probe_latency_ms']:.1f}ms"
        )
        logger.log(level, summary)
    
    def reset(self):
        """Reset all metrics"""
        with self._lock:
            self._metrics = PipelineMetrics()
            self._latency_window.clear()
            self._fps_counter = {'detection': 0, 'publish': 0}
            self._fps_last_reset = time.time()


# ============================================
# Debug Timer Context Manager
# ============================================
class DebugTimer:
    """Context manager for timing code blocks"""
    
    def __init__(self, name: str, log_threshold_ms: float = 50.0, 
                 log_level: int = logging.DEBUG):
        self.name = name
        self.log_threshold_ms = log_threshold_ms
        self.log_level = log_level
        self.start_time = 0.0
        self.elapsed_ms = 0.0
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000
        
        # Log if exceeds threshold
        if self.elapsed_ms >= self.log_threshold_ms:
            logger.log(
                self.log_level,
                f"[TIMER] {self.name}: {self.elapsed_ms:.2f}ms (threshold: {self.log_threshold_ms}ms)"
            )
        
        return False  # Don't suppress exceptions


# ============================================
# Pipeline State Logger
# ============================================
class PipelineStateLogger:
    """Periodic pipeline state logging"""
    
    def __init__(self, interval_seconds: float = 30.0):
        self.interval = interval_seconds
        self.last_log_time = 0.0
        self._metrics = Metrics()
    
    def maybe_log(self, force: bool = False):
        """Log state if interval has elapsed"""
        now = time.time()
        if force or (now - self.last_log_time >= self.interval):
            self._metrics.log_summary(logging.INFO)
            self.last_log_time = now


# ============================================
# Debug Utilities
# ============================================
def format_bbox(bbox: tuple) -> str:
    """Format bounding box for logging"""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return f"[{x1},{y1} {w}x{h}]"


def format_bytes(size_bytes: int) -> str:
    """Format bytes to human readable"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f}{unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f}TB"


def log_detection(camera_id: int, track_id: int, bbox: tuple, 
                  confidence: float, is_new: bool):
    """Log detection event with consistent format"""
    status = "[NEW]" if is_new else "[UPDATE]"
    logger.debug(
        f"{status} Camera {camera_id} | Track {track_id} | "
        f"bbox={format_bbox(bbox)} | conf={confidence:.2f}"
    )


def log_recognition(camera_id: int, track_id: int, qdrant_uuid: str,
                    similarity: float, action: str):
    """Log recognition event"""
    logger.info(
        f"[OK] {action} | Camera {camera_id} | Track {track_id} | "
        f"ID={qdrant_uuid[:8]}... | score={similarity:.2f}"
    )


def log_error(component: str, error: Exception, context: Dict[str, Any] = None):
    """Log error with full details for debugging"""
    error_type = type(error).__name__
    error_msg = str(error)
    stack_trace = traceback.format_exc()
    
    # Build context string
    context_str = ""
    if context:
        context_str = f"\n  Context: {json.dumps(context, indent=2)}"
    
    # Full error log
    logger.error(
        f"[ERROR] [{component}] {error_type}: {error_msg}"
        f"{context_str}\n"
        f"  Stack Trace:\n{stack_trace}"
    )


# ============================================
# Export singleton instance
# ============================================
metrics = Metrics()
state_logger = PipelineStateLogger(interval_seconds=30.0)
