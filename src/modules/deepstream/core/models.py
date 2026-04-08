import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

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
