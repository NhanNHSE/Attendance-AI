#!/usr/bin/env python3
"""
iCare Attendance Dashboard
============================
Real-time face recognition dashboard with per-camera MJPEG streams,
detection overlays via SocketIO, and attendance panel.

Usage:
  python3 dashboard.py
  python3 dashboard.py --port 8888

Then open: http://<jetson_ip>:8888
"""

import os
import sys
import json
import time
import threading
from datetime import datetime
from typing import Dict, List, Optional

from flask import Flask, Response, render_template, jsonify
from flask_socketio import SocketIO
import cv2
import numpy as np
import redis

# ============================================
# Configuration
# ============================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8888"))
DETECTION_CHANNEL = "icare:detections"  # Redis pubsub channel

# Camera config
CAMERAS_JSON = os.path.join(os.path.dirname(__file__), "cameras.json")

# ============================================
# Flask App
# ============================================
app = Flask(__name__, template_folder=os.path.join(os.path.dirname(__file__), "templates"))
app.config['SECRET_KEY'] = 'icare-dashboard-secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ============================================
# Camera Manager
# ============================================
class CameraStream:
    """Manages a single camera RTSP stream."""

    def __init__(self, cam_id: int, name: str, rtsp_url: str):
        self.cam_id = cam_id
        self.name = name
        self.rtsp_url = rtsp_url
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.fps = 0.0
        self.connected = False
        self._thread = None

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False

    def _reader(self):
        reconnect_delay = 3
        while self.running:
            print(f"[CAM-{self.cam_id}] Connecting to {self.rtsp_url}...")
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                self.connected = False
                print(f"[CAM-{self.cam_id}] Failed. Retry in {reconnect_delay}s...")
                time.sleep(reconnect_delay)
                continue

            self.connected = True
            print(f"[CAM-{self.cam_id}] Connected!")
            frame_count = 0
            fps_time = time.time()

            while self.running:
                ret, frame = cap.read()
                if not ret:
                    self.connected = False
                    print(f"[CAM-{self.cam_id}] Lost connection.")
                    break

                with self.lock:
                    self.frame = frame

                frame_count += 1
                elapsed = time.time() - fps_time
                if elapsed >= 3:
                    self.fps = frame_count / elapsed
                    frame_count = 0
                    fps_time = time.time()

            cap.release()
            time.sleep(reconnect_delay)

    def get_frame(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None


# Global camera registry
cameras: Dict[int, CameraStream] = {}
# Attendance data
attendance: Dict[str, dict] = {}  # name → {first_seen, cam_id, last_seen, active}
attendance_lock = threading.Lock()


def load_cameras():
    """Load cameras from cameras.json."""
    with open(CAMERAS_JSON, 'r') as f:
        data = json.load(f)

    for item in data.get("cameras", []):
        if not item.get("is_active", True):
            continue
        cam_id = item["id"]
        cam = CameraStream(
            cam_id=cam_id,
            name=item.get("name", f"Camera {cam_id}"),
            rtsp_url=item["rtsp_url"]
        )
        cameras[cam_id] = cam
        cam.start()
        print(f"[INIT] Started camera {cam_id}: {cam.name}")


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

            # Emit to all connected browsers
            socketio.emit("detection_update", {
                "cam_id": f"cam_{cam_id:02d}" if isinstance(cam_id, int) else cam_id,
                "detections": detections
            })

            # Update attendance
            now = datetime.now()
            with attendance_lock:
                for det in detections:
                    name = det.get("name", "Unknown")
                    if name == "Unknown":
                        continue
                    if name not in attendance:
                        attendance[name] = {
                            "name": name,
                            "first_seen": now.strftime("%H:%M:%S"),
                            "cam_id": cam_id,
                            "last_seen": time.time(),
                            "active": True
                        }
                    else:
                        attendance[name]["last_seen"] = time.time()
                        attendance[name]["cam_id"] = cam_id
                        attendance[name]["active"] = True

                # Mark inactive (not seen for 10s)
                for name in attendance:
                    if time.time() - attendance[name]["last_seen"] > 10:
                        attendance[name]["active"] = False

        except Exception as e:
            print(f"[REDIS] Error: {e}")


# ============================================
# MJPEG Generator
# ============================================
def generate_mjpeg(cam_id: int):
    """Generate MJPEG stream for a specific camera."""
    cam = cameras.get(cam_id)
    if not cam:
        return

    while True:
        frame = cam.get_frame()
        if frame is None:
            time.sleep(0.1)
            continue

        # Resize for web
        h, w = frame.shape[:2]
        if w > 960:
            scale = 960 / w
            frame = cv2.resize(frame, (960, int(h * scale)))

        ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ret:
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            jpeg.tobytes() +
            b'\r\n'
        )
        time.sleep(0.04)  # ~25 FPS


# ============================================
# Routes
# ============================================
@app.route('/')
def index():
    cam_list = [
        {"id": c.cam_id, "name": c.name}
        for c in sorted(cameras.values(), key=lambda x: x.cam_id)
    ]
    return render_template('dashboard.html', cameras=cam_list)


@app.route('/video_feed/<int:cam_id>')
def video_feed(cam_id):
    return Response(
        generate_mjpeg(cam_id),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/cameras')
def api_cameras():
    return jsonify([
        {
            "id": c.cam_id,
            "name": c.name,
            "connected": c.connected,
            "fps": round(c.fps, 1)
        }
        for c in cameras.values()
    ])


@app.route('/api/attendance')
def api_attendance():
    with attendance_lock:
        data = sorted(
            attendance.values(),
            key=lambda x: x.get("first_seen", ""),
            reverse=True
        )
    return jsonify(data)


@app.route('/health')
def health():
    return {'status': 'ok', 'cameras': len(cameras)}


# ============================================
# Main
# ============================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="iCare Attendance Dashboard")
    parser.add_argument('--port', type=int, default=DASHBOARD_PORT, help='Port (default: 8888)')
    args = parser.parse_args()

    print("=" * 55)
    print("  iCare Attendance Dashboard")
    print(f"  Web: http://0.0.0.0:{args.port}")
    print("=" * 55)

    # Load cameras
    load_cameras()

    # Start Redis subscriber
    redis_thread = threading.Thread(target=redis_subscriber, daemon=True)
    redis_thread.start()

    # Start web server
    socketio.run(app, host='0.0.0.0', port=args.port, allow_unsafe_werkzeug=True)
