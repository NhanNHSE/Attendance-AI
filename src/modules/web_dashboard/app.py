#!/usr/bin/env python3
"""
iCare AI Edge — Dashboard & Management Portal
================================================
Features:
  - Real-time attendance dashboard with video stream
  - Face registration management (upload, list, delete)
  - System configuration and monitoring
  
Usage:
  python3 app.py
  python3 app.py --rtsp rtsp://deepstream:8554/ds-output
"""

import os
import sys
import json
import time
import uuid
import base64
import shutil
import threading
import subprocess
from datetime import datetime
from typing import Dict, Optional
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

from flask import Flask, Response, render_template, jsonify, request
from flask_socketio import SocketIO
import cv2
import redis
import numpy as np

# ============================================
# Configuration
# ============================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8888"))
DETECTION_CHANNEL = "icare:detections"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)
COLLECTION_NAME = "face-2"

# Default RTSP
DEFAULT_RTSP = os.getenv("DS_RTSP_URL", "rtsp://deepstream:8554/ds-output")

# Upload folder
UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "/app/test_faces")

# ============================================
# Flask App
# ============================================
app = Flask(__name__,
    template_folder=os.path.join(os.path.abspath(os.path.dirname(__file__)), "templates"),
    static_folder=os.path.join(os.path.abspath(os.path.dirname(__file__)), "static")
)
app.config['SECRET_KEY'] = 'icare-dashboard-secret'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")


# ============================================
# DeepStream Stream Reader
# ============================================
class DeepStreamReader:
    """Reads the single tiled RTSP output from DeepStream."""

    def __init__(self, rtsp_url: str):
        self.rtsp_url = rtsp_url
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.connected = False
        self.fps = 0.0
        self._thread = None

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False

    def _reader(self):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|analyzeduration;1000000|fflags;nobuffer"
        reconnect_delay = 3
        while self.running:
            print(f"[STREAM] Connecting to {self.rtsp_url}...")
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)

            if not cap.isOpened():
                self.connected = False
                print(f"[STREAM] Failed to connect. Retry in {reconnect_delay}s...")
                time.sleep(reconnect_delay)
                continue

            self.connected = True
            print("[STREAM] Connected!")
            frame_count = 0
            fps_time = time.time()

            while self.running:
                ret, frame = cap.read()
                if not ret:
                    self.connected = False
                    print("[STREAM] Connection lost. Reconnecting...")
                    break
                with self.lock:
                    self.frame = frame
                frame_count += 1
                elapsed = time.time() - fps_time
                if elapsed >= 3:
                    self.fps = round(frame_count / elapsed, 1)
                    frame_count = 0
                    fps_time = time.time()
            cap.release()
            time.sleep(reconnect_delay)

    def get_frame(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None


# Global state
ds_reader: Optional[DeepStreamReader] = None
attendance: Dict[str, dict] = {}
attendance_lock = threading.Lock()


# ============================================
# Redis Detection Subscriber
# ============================================
def redis_subscriber():
    """Subscribe to detection events from AI Consumer."""
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT)
    pubsub = r.pubsub()
    pubsub.subscribe(DETECTION_CHANNEL)
    print(f"[REDIS] Subscribed to '{DETECTION_CHANNEL}'")

    for message in pubsub.listen():
        if message["type"] != "message":
            continue
        try:
            data = json.loads(message["data"])
            cam_id = data.get("cam_id")
            detections = data.get("detections", [])

            socketio.emit("detection_update", {
                "cam_id": cam_id,
                "detections": detections
            })

            now = datetime.now()
            with attendance_lock:
                for det in detections:
                    name = det.get("name", "Unknown")
                    if name == "Unknown":
                        continue
                    score = det.get("score", 0.0)
                    if name not in attendance:
                        attendance[name] = {
                            "name": name,
                            "first_seen": now.strftime("%H:%M:%S"),
                            "cam_id": cam_id,
                            "last_seen": time.time(),
                            "score": score,
                            "active": True
                        }
                    else:
                        attendance[name]["last_seen"] = time.time()
                        attendance[name]["cam_id"] = cam_id
                        attendance[name]["score"] = max(attendance[name].get("score", 0), score)
                        attendance[name]["active"] = True

                for n in attendance:
                    if time.time() - attendance[n]["last_seen"] > 10:
                        attendance[n]["active"] = False
        except Exception as e:
            print(f"[REDIS] Error: {e}")


# ============================================
# MJPEG Generator
# ============================================
def generate_mjpeg():
    while True:
        frame = ds_reader.get_frame() if ds_reader else None
        if frame is None:
            time.sleep(0.1)
            continue
        h, w = frame.shape[:2]
        if w > 1280:
            scale = 1280 / w
            frame = cv2.resize(frame, (1280, int(h * scale)))
        ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ret:
            continue
        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            jpeg.tobytes() +
            b'\r\n'
        )
        time.sleep(0.04)


# ============================================
# Qdrant Helper
# ============================================
def get_qdrant_client():
    from qdrant_client import QdrantClient
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=5.0)


# ============================================
# Routes — Pages
# ============================================
@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_mjpeg(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/health')
def health():
    return {'status': 'ok'}


# ============================================
# API — Dashboard Stats
# ============================================
@app.route('/api/status')
def api_status():
    return jsonify({
        "connected": ds_reader.connected if ds_reader else False,
        "fps": ds_reader.fps if ds_reader else 0,
        "rtsp_url": ds_reader.rtsp_url if ds_reader else ""
    })


@app.route('/api/attendance')
def api_attendance():
    with attendance_lock:
        data = sorted(
            attendance.values(),
            key=lambda x: x.get("first_seen", ""),
            reverse=True
        )
    return jsonify(data)


# ============================================
# API — Face Management (4.2)
# ============================================
@app.route('/api/faces', methods=['GET'])
def api_list_faces():
    """List all registered faces from Qdrant."""
    try:
        client = get_qdrant_client()
        result = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            with_payload=True,
            with_vectors=False
        )
        faces = []
        for point in result[0]:
            faces.append({
                "id": str(point.id),
                "name": point.payload.get("name", "?"),
                "num_images": point.payload.get("num_images", 0),
                "images": point.payload.get("images", []),
                "registered_at": point.payload.get("registered_at", "")
            })
        return jsonify({"faces": faces, "total": len(faces)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/faces/<face_id>', methods=['DELETE'])
def api_delete_face(face_id):
    """Delete a registered face from Qdrant."""
    try:
        from qdrant_client import models
        client = get_qdrant_client()
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(points=[face_id])
        )
        return jsonify({"ok": True, "deleted": face_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/faces/upload', methods=['POST'])
def api_upload_face():
    """Upload face images and register. Expects multipart form: name + files[]."""
    name = request.form.get('name', '').strip()
    if not name:
        return jsonify({"error": "Name is required"}), 400

    files = request.files.getlist('files')
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    # Save images to temp folder
    person_dir = os.path.join(UPLOAD_FOLDER, name.replace(" ", "_"))
    os.makedirs(person_dir, exist_ok=True)

    saved_files = []
    for f in files:
        if f.filename:
            ext = os.path.splitext(f.filename)[1].lower()
            if ext in {'.jpg', '.jpeg', '.png', '.bmp'}:
                safe_name = f"{len(saved_files) + 1}{ext}"
                path = os.path.join(person_dir, safe_name)
                f.save(path)
                saved_files.append(safe_name)

    if not saved_files:
        return jsonify({"error": "No valid image files"}), 400

    # Run register_face.py
    try:
        result = subprocess.run(
            ["python3", "src/scripts/register_face.py", "--person", person_dir],
            capture_output=True, text=True, timeout=60,
            env={**os.environ, "INFERENCE_BACKEND": "trt"}
        )
        output = result.stdout + result.stderr
        success = "✅" in output
        return jsonify({
            "ok": success,
            "name": name,
            "images": len(saved_files),
            "output": output
        })
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Registration timed out"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================
# API — System Info (4.3)
# ============================================
@app.route('/api/system')
def api_system():
    """Get system metrics (CPU, memory, GPU, disk)."""
    info = {}
    
    # CPU usage
    try:
        with open('/proc/loadavg', 'r') as f:
            load = f.read().split()[:3]
            info['cpu_load'] = {'1m': float(load[0]), '5m': float(load[1]), '15m': float(load[2])}
    except:
        info['cpu_load'] = {'1m': 0, '5m': 0, '15m': 0}

    # Memory
    try:
        with open('/proc/meminfo', 'r') as f:
            meminfo = {}
            for line in f:
                parts = line.split(':')
                if len(parts) == 2:
                    key = parts[0].strip()
                    val = int(parts[1].strip().split()[0])  # kB
                    meminfo[key] = val
            total = meminfo.get('MemTotal', 0)
            available = meminfo.get('MemAvailable', 0)
            used = total - available
            info['memory'] = {
                'total_mb': round(total / 1024),
                'used_mb': round(used / 1024),
                'available_mb': round(available / 1024),
                'percent': round(used / total * 100, 1) if total > 0 else 0
            }
    except:
        info['memory'] = {'total_mb': 0, 'used_mb': 0, 'available_mb': 0, 'percent': 0}

    # GPU (Jetson tegrastats)
    try:
        result = subprocess.run(
            ['cat', '/sys/devices/gpu.0/load'],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0:
            info['gpu_load'] = round(int(result.stdout.strip()) / 10, 1)
        else:
            info['gpu_load'] = 0
    except:
        info['gpu_load'] = 0

    # Temperature
    try:
        temps = {}
        thermal_dir = '/sys/class/thermal/'
        if os.path.exists(thermal_dir):
            for zone in sorted(os.listdir(thermal_dir)):
                if zone.startswith('thermal_zone'):
                    try:
                        with open(os.path.join(thermal_dir, zone, 'temp'), 'r') as f:
                            temp = int(f.read().strip()) / 1000
                        with open(os.path.join(thermal_dir, zone, 'type'), 'r') as f:
                            name = f.read().strip()
                        temps[name] = temp
                    except:
                        pass
        info['temperatures'] = temps
    except:
        info['temperatures'] = {}

    # Disk
    try:
        stat = shutil.disk_usage('/app')
        info['disk'] = {
            'total_gb': round(stat.total / (1024**3), 1),
            'used_gb': round(stat.used / (1024**3), 1),
            'free_gb': round(stat.free / (1024**3), 1),
            'percent': round(stat.used / stat.total * 100, 1)
        }
    except:
        info['disk'] = {'total_gb': 0, 'used_gb': 0, 'free_gb': 0, 'percent': 0}

    # Uptime
    try:
        with open('/proc/uptime', 'r') as f:
            uptime_secs = float(f.read().split()[0])
            hours = int(uptime_secs // 3600)
            minutes = int((uptime_secs % 3600) // 60)
            info['uptime'] = f"{hours}h {minutes}m"
    except:
        info['uptime'] = '-'

    return jsonify(info)


@app.route('/api/cameras')
def api_cameras():
    """Get camera configuration."""
    try:
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), 'configs', 'cameras.json')
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                data = json.load(f)
            # Mask credentials in RTSP URLs for display
            cameras = data.get("cameras", [])
            for cam in cameras:
                url = cam.get("rtsp_url", "")
                if "@" in url:
                    # Hide password: rtsp://admin:***@192.168.1.x:554/...
                    parts = url.split("@")
                    prefix = parts[0].rsplit(":", 1)[0]  # rtsp://admin
                    cam["rtsp_url_display"] = f"{prefix}:***@{parts[1]}"
                else:
                    cam["rtsp_url_display"] = url
            return jsonify({"cameras": cameras})
        else:
            return jsonify({"cameras": [], "error": "cameras.json not found"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/config')
def api_config():
    """Get current recognition config."""
    return jsonify({
        "recognition_threshold": float(os.getenv("RECOGNITION_THRESHOLD", "0.4")),
        "checkin_cooldown": float(os.getenv("CHECKIN_COOLDOWN", "60.0")),
        "track_update_interval": float(os.getenv("TRACK_UPDATE_INTERVAL", "1.0")),
        "qdrant_url": QDRANT_URL,
        "redis_host": REDIS_HOST,
        "redis_port": REDIS_PORT,
        "collection": COLLECTION_NAME
    })


# ============================================
# Entrypoint Function (called by src/entrypoint.py)
# ============================================
def start_dashboard(rtsp_url=None, port=None):
    """Start dashboard as a subprocess — no argparse needed."""
    global ds_reader
    
    rtsp = rtsp_url or DEFAULT_RTSP
    web_port = port or DASHBOARD_PORT

    print("=" * 55)
    print("  iCare Attendance Dashboard")
    print(f"  RTSP: {rtsp}")
    print(f"  Web:  http://0.0.0.0:{web_port}")
    print("=" * 55)

    ds_reader = DeepStreamReader(rtsp)
    ds_reader.start()

    redis_thread = threading.Thread(target=redis_subscriber, daemon=True)
    redis_thread.start()

    socketio.run(app, host='0.0.0.0', port=web_port, allow_unsafe_werkzeug=True)


# ============================================
# Main (standalone mode)
# ============================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="iCare Attendance Dashboard")
    parser.add_argument('--rtsp', type=str, default=DEFAULT_RTSP)
    parser.add_argument('--port', type=int, default=DASHBOARD_PORT)
    args = parser.parse_args()
    start_dashboard(rtsp_url=args.rtsp, port=args.port)
