import os
import json
import logging
import threading
import requests
from typing import List, Dict, Optional

from src.modules.deepstream.core.models import CameraConfig
from src.modules.common.logger import logger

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
        # We assume cameras.json is in src/configs/
        src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        config_path = os.path.join(src_dir, "configs", self.config_file)
        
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
