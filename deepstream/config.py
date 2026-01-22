"""
DeepStream Configuration (Redis Queue Version)
================================================
Centralized configuration with validation and debug options.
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
# Tracking Configuration
# ============================================
TRACK_UPDATE_INTERVAL = float(os.getenv("TRACK_UPDATE_INTERVAL", "10.0"))  # seconds
TRACK_STALE_TIMEOUT = float(os.getenv("TRACK_STALE_TIMEOUT", "60.0"))  # seconds

# ============================================
# Logging & Debug
# ============================================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"
METRICS_LOG_INTERVAL = float(os.getenv("METRICS_LOG_INTERVAL", "30.0"))  # seconds
LOG_EVERY_FRAME = os.getenv("LOG_EVERY_FRAME", "false").lower() == "true"

# ============================================
# Performance Tuning
# ============================================
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "4"))  # Should match number of cameras
PROBE_LATENCY_THRESHOLD_MS = float(os.getenv("PROBE_LATENCY_THRESHOLD_MS", "50.0"))


# ============================================
# Config Validation & Summary
# ============================================
def validate_config():
    """Validate configuration values"""
    errors = []
    
    if REDIS_PORT < 1 or REDIS_PORT > 65535:
        errors.append(f"Invalid REDIS_PORT: {REDIS_PORT}")
    
    if STREAM_WIDTH < 320 or STREAM_WIDTH > 4096:
        errors.append(f"Invalid STREAM_WIDTH: {STREAM_WIDTH}")
    
    if STREAM_HEIGHT < 240 or STREAM_HEIGHT > 2160:
        errors.append(f"Invalid STREAM_HEIGHT: {STREAM_HEIGHT}")
    
    if BATCH_SIZE < 1 or BATCH_SIZE > 16:
        errors.append(f"Invalid BATCH_SIZE: {BATCH_SIZE}")
    
    if MAX_QUEUE_SIZE < 10 or MAX_QUEUE_SIZE > 10000:
        errors.append(f"Invalid MAX_QUEUE_SIZE: {MAX_QUEUE_SIZE}")
    
    return errors


def print_config_summary():
    """Print configuration summary for debugging"""
    summary = f"""
╔══════════════════════════════════════════════════════════════╗
║                 iCare DeepStream Configuration               ║
╠══════════════════════════════════════════════════════════════╣
║ Redis:      {REDIS_HOST}:{REDIS_PORT} (queue: {REDIS_QUEUE_KEY})
║ Video:      {STREAM_WIDTH}x{STREAM_HEIGHT} @ {RTSP_LATENCY}ms latency
║ Batch:      {BATCH_SIZE} cameras
║ Queue:      Max {MAX_QUEUE_SIZE} items, {NUM_PUBLISHERS} publishers
║ Tracking:   Update every {TRACK_UPDATE_INTERVAL}s, stale after {TRACK_STALE_TIMEOUT}s
║ Debug:      {LOG_LEVEL} level, debug_mode={DEBUG_MODE}
╚══════════════════════════════════════════════════════════════╝
"""
    print(summary)


# Validate on import in debug mode
if DEBUG_MODE:
    errors = validate_config()
    if errors:
        print(f"[WARNING] Configuration errors: {errors}")
