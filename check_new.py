import cv2
import base64
from typing import Iterator, Optional, List, Dict, Any
from core.face_model import FaceAnalysis
import asyncio
import threading
import queue
import time
import requests
import json

#CAMERA_URL = 0
CAMERA_URL="rtsp://admin:admin@192.168.1.15:554/unicaststream/1"
CAP_WIDTH = 1280
CAP_HEIGHT = 720
DRAW_LANDMARKS = True
DRAW_SCORES = True
DRAW_SIZES = True
DETECT_THRESHOLD = 0.6
WINDOW_NAME = "Camera"

API_BASE_URL = "http://127.0.0.1:8000" 
MEETING_ID = 2 
CHECKIN_ENDPOINT = f"{API_BASE_URL}/api/v1/attendance/check-in/{MEETING_ID}"

def encode_b64(frame) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return ""
    return base64.b64encode(buf).decode("utf-8")

class CameraThread(threading.Thread):
    """Thread riêng cho camera capture"""
    def __init__(self, queue_out):
        super().__init__(daemon=True)
        self.queue_out = queue_out
        self.running = True
        
    def run(self):
        cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(CAMERA_URL)
        if not cap.isOpened():
            print("Không mở được camera")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        while self.running:
            ok, frame = cap.read()
            if not ok:
                continue
            self.queue_out.put(frame)
        
        cap.release()

class APIThread(threading.Thread):
    """Thread riêng cho gửi API"""
    def __init__(self, queue_in):
        super().__init__(daemon=True)
        self.queue_in = queue_in
        self.running = True
        
    def run(self):
        while self.running:
            try:
                img_b64 = self.queue_in.get(timeout=1)
                if img_b64 is None:
                    break
                    
                payload = {"image_base64": img_b64}
                start_time = time.time()
                response = requests.post(CHECKIN_ENDPOINT, json=payload, timeout=30)
                end_time = time.time()
                
                print(f"[API] Phản hồi sau {end_time - start_time:.2f}s | Status: {response.status_code}")
                try:
                    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
                except:
                    print(response.text)
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[API] Lỗi: {e}")

def check_in_camera():
    fa = FaceAnalysis(
        det_name='yolov5l-face',
        rec_name=None,
        ga_name=None,
        mask_detector=None,
        max_size=[640, 640],
        max_det_batch_size=1,
        max_rec_batch_size=1,
        backend_name='onnx',
        force_fp16=False,
        triton_uri=None,
        root_dir='./models'
    )

    # Queue để giao tiếp giữa các thread
    camera_queue = queue.Queue(maxsize=2)  # Giữ tối đa 2 frame để tránh lag
    api_queue = queue.Queue(maxsize=5)

    # Khởi động thread
    cam_thread = CameraThread(camera_queue)
    api_thread = APIThread(api_queue)
    
    cam_thread.start()
    api_thread.start()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)


    frame_count = 0
    try:
        while True:
            try:
                frame = camera_queue.get(timeout=1)
            except queue.Empty:
                continue

            frame_count += 1
            orig_frame = frame.copy()

            # Detect (không cần asyncio.run - gọi sync trực tiếp nếu có)
            faces = loop.run_until_complete(fa.get(
                images=[frame],
                extract_embedding=False,
                extract_ga=False,
                detect_masks=False,
                return_face_data=False,
                threshold=DETECT_THRESHOLD,
                min_face_size=0,
                limit_faces=0,
            ))
            faces = faces[0] if faces else []

            frame = fa.draw_faces(
                frame, faces,
                draw_landmarks=DRAW_LANDMARKS,
                draw_scores=DRAW_SCORES,
                draw_sizes=DRAW_SIZES
            )

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            # Mỗi 5 frame -> gửi API (không chặn)
            if frame_count % 5 == 0 and len(faces) != 0:
                frame_count = 0
                try:
                    api_queue.put_nowait(encode_b64(orig_frame))
                except queue.Full:
                    pass  # Bỏ qua nếu queue full

    finally:
        cam_thread.running = False
        api_thread.running = False
        cv2.destroyAllWindows()

if __name__ == "__main__":
    print("="*50)
    print("Trạm điểm danh TỰ ĐỘNG đã khởi động.")
    print(f"Endpoint: {CHECKIN_ENDPOINT}")
    print("Nhấn 'q' để thoát.")
    print("="*50)
    
    check_in_camera()