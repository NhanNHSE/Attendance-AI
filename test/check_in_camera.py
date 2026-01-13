#docker compose exec web python3 /app/test/check_in_camera.py
import cv2
import time
import base64
import json
import asyncio
import threading
from collections import deque
from queue import Queue, Empty
from typing import Iterator, Optional

import requests

# Settings
FRAME_INTERVAL = 5
DRAW_FPS = True
CAM_WIDTH, CAM_HEIGHT = 640, 640
JPEG_QUALITY = 85

# CAMERA_URL="rtsp://admin:admin@192.168.1.60:554/unicaststream/1"
CAMERA_URL="rtsp://admin:admin@192.168.1.9:554/unicaststream/1"
# CAMERA_URL="rtsp://admin:admin@192.168.1.59:554/unicaststream/1"
# CAMERA_URL="rtsp://admin:admin@192.168.1.62:554/unicaststream/1"
# CAMERA_URL="rtsp://admin:admin@192.168.1.76:554/unicaststream/1"



API_BASE_URL = "http://127.0.0.1:8000" 
MEETING_ID = 1
CHECKIN_ENDPOINT = f"{API_BASE_URL}/api/v1/attendance/check-in/{MEETING_ID}"

def draw_overlay(img, text, y=24):
    if not text:
        return img
    pad = 6
    w = 9 * len(text) + 2 * pad
    cv2.rectangle(img, (6, y-18), (6 + w, y + 6), (0, 0, 0), -1)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                (0, 255, 255), 1, cv2.LINE_AA)
    return img

def encode_to_b64(frame) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("utf-8")

def api_checkin_worker(api_q: Queue, stop_flag: threading.Event):
    while not stop_flag.is_set():
        try:
            b64_image_to_checkin = api_q.get(timeout=1)
            
            print("\n[API Worker] Nhận được ảnh, đang gửi điểm danh...")
            payload = {"image_base64": b64_image_to_checkin}
            
            try:
                start_time = time.time()
                response = requests.post(CHECKIN_ENDPOINT, json=payload, timeout=30)
                end_time = time.time()
                
                print(f"[API Worker] Server phản hồi sau {end_time - start_time:.2f} giây.")
                print(f"[API Worker] Status Code: {response.status_code}")
                
                print("--- [API Worker] KET QUA TU SERVER ---")
                try:
                    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
                except json.JSONDecodeError:
                    print(response.text)
                print("-------------------------------------\n")
                
            except requests.exceptions.RequestException as e:
                print(f"\n[API Worker] LỖI: Không thể kết nối đến server. {e}\n")
            
            api_q.task_done()

        except Empty:
            pass
        except Exception as e:
            print(f"\n[API Worker] LỖI không xác định: {e}\n")


def check_in_camera() -> Iterator[Optional[str]]:
    # Open camera
    cap = None

    import os
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = "rtsp_transport;tcp"
    backends_to_try = (
        (cv2.CAP_FFMPEG, "FFMPEG"),
        (cv2.CAP_MSMF, "MSMF"), 
        (cv2.CAP_DSHOW, "DSHOW")
    )

    for backend_flag, backend_name in backends_to_try:
        print(f"Đang thử mở camera với backend: {backend_name}...")
        cap = cv2.VideoCapture(CAMERA_URL, backend_flag)
        if cap and cap.isOpened():
            print(f"=> Kết nối thành công với backend {backend_name}!")
            break
        else:
            print(f"=> Thất bại với backend {backend_name}.")
            if cap:
                cap.release() 
    
    if not cap or not cap.isOpened():
        time.sleep(5) 
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    window_name = "Face Auto Check-in - Press Q to Exit"

    api_q = Queue(maxsize=5)
    stop_flag = threading.Event()
    threading.Thread(target=api_checkin_worker, args=(api_q, stop_flag), daemon=True).start()

    frame_count = 0
    times = deque(maxlen=60)
    status = "Mode: auto check"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                status = "Error: Cannot read frame"
                break

            now = time.time()
            times.append(now)
            if DRAW_FPS and len(times) > 2:
                fps = (len(times)-1) / (times[-1] - times[0])
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            frame_count += 1
            if frame_count >= FRAME_INTERVAL:
                frame_count = 0
                small = cv2.resize(frame, (640, 480)) 
                try:
                    b64 = encode_to_b64(small)
                    api_q.put_nowait(b64)
                    status = f"Sent frame at {time.strftime('%H:%M:%S')}"
                    yield b64 
                except Exception as e:
                    status = f"Error: {e}"
                    yield None
            
            
            vis = draw_overlay(frame.copy(), status, y=44)
            cv2.imshow(window_name, vis)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        print("Stopping threads and releasing camera...")
        stop_flag.set()
        if cap: cap.release()
        # cv2.destroyAllWindows()

if __name__ == "__main__":
    print("="*50)
    print("Trạm điểm danh TỰ ĐỘNG đã khởi động.")
    print(f"Endpoint đang gọi: {CHECKIN_ENDPOINT}")
    print(" - Chương trình sẽ tự động chụp và gửi ảnh điểm danh theo định kỳ.")
    print(" - Nhấn phím 'q' để thoát.")
    print("="*50)
    # Vòng lặp này chỉ để giữ chương trình chạy, logic chính nằm trong check_in_camera
    for _ in check_in_camera():
        pass
