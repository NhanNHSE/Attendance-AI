"""
DeepStream Configuration (Redis Queue Version)
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ============================================
# Redis Configuration  
# ============================================
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_QUEUE_KEY = os.getenv("REDIS_QUEUE_KEY", "icare:frames")

# ============================================
# API Configuration (for fetching cameras)
# ============================================
API_BASE_URL = os.getenv("API_BASE_URL", "http://web:8000")
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "10"))

# ============================================
# Stream Processing Configuration
# ============================================
FRAME_INTERVAL = int(os.getenv("FRAME_INTERVAL", "5"))
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "85"))
MAX_QUEUE_SIZE = int(os.getenv("MAX_QUEUE_SIZE", "100"))

# ============================================
# Video Stream Configuration
# ============================================
STREAM_WIDTH = int(os.getenv("STREAM_WIDTH", "1280"))
STREAM_HEIGHT = int(os.getenv("STREAM_HEIGHT", "720"))
RTSP_LATENCY = int(os.getenv("RTSP_LATENCY", "200"))
DROP_FRAMES = os.getenv("DROP_FRAMES", "true").lower() == "true"

# ============================================
# Publisher Configuration
# ============================================
NUM_PUBLISHERS = int(os.getenv("NUM_PUBLISHERS", "2"))

# ============================================
# Logging
# ============================================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
