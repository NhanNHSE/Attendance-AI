#!/usr/bin/env python3
"""
Web Stream Viewer
==================
Converts DeepStream RTSP output to MJPEG for browser viewing.

Usage:
  python3 web_viewer.py                          # Default: rtsp://localhost:8554/ds-output
  python3 web_viewer.py --rtsp rtsp://192.168.1.43:8554/ds-output
  python3 web_viewer.py --port 8888

Then open: http://<jetson_ip>:8888
"""

import os
import sys
import time
import argparse
import threading
from flask import Flask, Response, render_template_string
import cv2

app = Flask(__name__)

# Global frame storage
latest_frame = None
frame_lock = threading.Lock()

# ============================================
# RTSP Reader Thread
# ============================================
def rtsp_reader(rtsp_url):
    global latest_frame
    reconnect_delay = 2

    while True:
        print(f"[STREAM] Connecting to {rtsp_url}...")
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print(f"[STREAM] Failed to connect. Retry in {reconnect_delay}s...")
            time.sleep(reconnect_delay)
            continue

        print("[STREAM] Connected!")
        fps_count = 0
        fps_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[STREAM] Lost connection. Reconnecting...")
                break

            with frame_lock:
                latest_frame = frame

            # FPS counter
            fps_count += 1
            if time.time() - fps_time >= 5:
                fps = fps_count / (time.time() - fps_time)
                print(f"[STREAM] FPS: {fps:.1f}")
                fps_count = 0
                fps_time = time.time()

        cap.release()
        time.sleep(reconnect_delay)


# ============================================
# MJPEG Generator
# ============================================
def generate_mjpeg():
    while True:
        with frame_lock:
            frame = latest_frame

        if frame is None:
            # No frame yet — send placeholder
            placeholder = bytearray(b'\xff\xd8\xff\xe0' + b'\x00' * 100 + b'\xff\xd9')
            time.sleep(0.1)
            continue

        # Encode frame as JPEG
        ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            jpeg.tobytes() +
            b'\r\n'
        )
        time.sleep(0.033)  # ~30 FPS max


# ============================================
# Web Routes
# ============================================
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>iCare Stream Viewer</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            background: #111;
            color: #fff;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            display: flex;
            flex-direction: column;
            align-items: center;
            min-height: 100vh;
        }
        header {
            padding: 16px 24px;
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            width: 100%;
            text-align: center;
            border-bottom: 1px solid #333;
        }
        header h1 {
            font-size: 1.4em;
            font-weight: 600;
            background: linear-gradient(90deg, #00d2ff, #3a7bd5);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        header p { color: #888; font-size: 0.85em; margin-top: 4px; }
        .stream-container {
            flex: 1;
            display: flex;
            align-items: flex-start;
            justify-content: center;
            padding: 20px;
            width: 100%;
            overflow: auto;
        }
        .stream-container img {
            width: 95%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 0 40px rgba(0, 210, 255, 0.15);
        }
        .status {
            position: fixed;
            bottom: 16px;
            right: 16px;
            background: rgba(0,0,0,0.7);
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 0.8em;
            color: #0f0;
        }
        .status::before {
            content: '●';
            margin-right: 6px;
            animation: blink 1.5s infinite;
        }
        @keyframes blink {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.3; }
        }
    </style>
</head>
<body>
    <header>
        <h1>iCare AI Edge — Stream Viewer</h1>
        <p>{{ rtsp_url }}</p>
    </header>
    <div class="stream-container">
        <img src="/stream" alt="Live Stream" />
    </div>
    <div class="status">LIVE</div>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_PAGE, rtsp_url=app.config.get('RTSP_URL', ''))


@app.route('/stream')
def stream():
    return Response(
        generate_mjpeg(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/health')
def health():
    return {'status': 'ok', 'frame': latest_frame is not None}


# ============================================
# Main
# ============================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Web viewer for DeepStream RTSP")
    parser.add_argument('--rtsp', default='rtsp://localhost:8554/ds-output',
                        help='RTSP URL (default: rtsp://localhost:8554/ds-output)')
    parser.add_argument('--port', type=int, default=8888,
                        help='Web server port (default: 8888)')
    args = parser.parse_args()

    app.config['RTSP_URL'] = args.rtsp

    print("=" * 50)
    print("  iCare Stream Viewer")
    print(f"  RTSP: {args.rtsp}")
    print(f"  Web:  http://0.0.0.0:{args.port}")
    print("=" * 50)

    # Start RTSP reader in background
    t = threading.Thread(target=rtsp_reader, args=(args.rtsp,), daemon=True)
    t.start()

    # Start web server
    app.run(host='0.0.0.0', port=args.port, threaded=True)
