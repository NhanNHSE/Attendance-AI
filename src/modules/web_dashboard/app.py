#!/usr/bin/env python3
"""
iCare Attendance Dashboard
============================
Real-time attendance dashboard that reads DeepStream's tiled RTSP output
(which already has OSD bboxes + tracking IDs drawn) and provides
an attendance panel via SocketIO detection events.

Usage:
  python3 dashboard.py
  python3 dashboard.py --rtsp rtsp://deepstream:8554/ds-output

Then open: http://<jetson_ip>:8888
"""

import os
import sys
import json
import time
import threading
from datetime import datetime
from typing import Dict, Optional

from flask import Flask, Response, render_template, jsonify
from flask_socketio import SocketIO
import cv2
import redis

# ============================================
# Configuration
# ============================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8888"))
DETECTION_CHANNEL = "icare:detections"

# Default RTSP: DeepStream tiled output (from inside Docker network)
DEFAULT_RTSP = os.getenv("DS_RTSP_URL", "rtsp://deepstream:8554/ds-output")

# ============================================
# Flask App
# ============================================
app = Flask(__name__, template_folder=os.path.join(os.path.abspath(os.path.dirname(__file__)), "templates"))
app.config['SECRET_KEY'] = 'icare-dashboard-secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")


# ============================================
# DeepStream Stream Reader
# ============================================
class DeepStreamReader:
    """Reads the single tiled RTSP output from DeepStream (already has OSD bboxes)."""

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
        # Force TCP transport for RTSP (more reliable in Docker networks)
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|analyzeduration;1000000|fflags;nobuffer"
        reconnect_delay = 3
        while self.running:
            print(f"[STREAM] Connecting to {self.rtsp_url}...")
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)  # 10s timeout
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


# Global stream reader
ds_reader: Optional[DeepStreamReader] = None

# Attendance data
attendance: Dict[str, dict] = {}
attendance_lock = threading.Lock()


# ============================================
# Redis Detection Subscriber
# ============================================
def redis_subscriber():
    """Subscribe to detection events from AI Consumer for attendance list."""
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

            # Emit to all connected browsers (for attendance panel)
            socketio.emit("detection_update", {
                "cam_id": cam_id,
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
def generate_mjpeg():
    """Generate MJPEG stream from DeepStream tiled output."""
    while True:
        frame = ds_reader.get_frame() if ds_reader else None
        if frame is None:
            time.sleep(0.1)
            continue

        # Resize for web (keep aspect ratio, max width 1280)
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
        time.sleep(0.04)  # ~25 FPS


# ============================================
# Routes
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


@app.route('/health')
def health():
    return {'status': 'ok'}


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

    # Start DeepStream stream reader
    ds_reader = DeepStreamReader(rtsp)
    ds_reader.start()

    # Start Redis subscriber
    redis_thread = threading.Thread(target=redis_subscriber, daemon=True)
    redis_thread.start()

    # Start web server (blocking)
    socketio.run(app, host='0.0.0.0', port=web_port, allow_unsafe_werkzeug=True)


# ============================================
# Main (standalone mode)
# ============================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="iCare Attendance Dashboard")
    parser.add_argument('--rtsp', type=str, default=DEFAULT_RTSP,
                        help='DeepStream RTSP output URL')
    parser.add_argument('--port', type=int, default=DASHBOARD_PORT,
                        help='Dashboard web port (default: 8888)')
    args = parser.parse_args()

    start_dashboard(rtsp_url=args.rtsp, port=args.port)

