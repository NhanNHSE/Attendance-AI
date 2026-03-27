# 🧠 iCare AI Edge — Project Context

Đây là tài liệu "bộ nhớ dự án" chứa toàn bộ thông tin kiến trúc, cấu trúc thư mục, luồng dữ liệu và tech stack của dự án iCare AI Edge. Các AI Agent khi làm việc với repository này CẦN đọc file này đầu tiên để nắm rõ bối cảnh hệ thống.

---

## 1. 🎯 Mục tiêu dự án
- **Bài toán:** Nhận diện khuôn mặt và điểm danh thời gian thực từ nhiều luồng camera (RTSP) chạy tối ưu trên thiết bị biên (Edge Device - cụ thể là NVIDIA Jetson AGX Xavier).
- **Input:** Các luồng RTSP từ IP Camera.
- **Output:**
  - Nhận diện danh tính người trong camera.
  - Ghi nhận lịch sử điểm danh (vào database/API backend).
  - Trực quan hóa dữ liệu (Web Dashboard cho xem luồng cam + bounding box bounding bbox).
- **Hard constraints:** Phải chạy thời gian thực (real-time >= 25 FPS/cam), hỗ trợ 4-5 camera đồng thời trên giới hạn phần cứng của Jetson.

---

## 2. 🗂️ Cấu trúc thư mục

```text
icare_ai_edge/
├── deepstream/                  # Core pipeline sử dụng NVIDIA DeepStream
│   ├── stream_manager_nvinfer.py  # Script chính: Nhận RTSP, detect (YOLO), push vào Redis
│   ├── redis_consumer_nvinfer.py  # Script AI Consumer: Lấy ảnh crop từ Redis -> Recognize -> Qdrant
│   ├── register_face.py         # Tool đăng ký khuôn mặt vào Qdrant DB
│   ├── dashboard.py             # Web dashboard Flask + SocketIO cho Real-time view
│   ├── cameras.json             # Nguồn camera dự phòng
│   ├── nvinfer/                 # Cấu hình DeepStream YOLO parser, labels, engine
│   └── templates/               # Giao diện HTML của Dashboard
├── core/                        # Logic AI Models Python (không dùng DeepStream)
│   ├── face_model.py            # Wrap model detect/recognize (ONNX/TensorRT backend)
│   └── model_zoo/               # Source code các model ONNX/TRT
├── services/                    # Tương tác với hệ thống ngoài
│   ├── vector_service.py        # Connect & search Qdrant DB
│   └── api_requests, etc.       # Push event về server backend trung tâm
├── models/                      # Chứa file weights (.onnx, .engine) - Thường bị ignore trên git
├── docker-compose.yml           # Khởi chạy hạ tầng (Redis, Qdrant, containers)
├── main.py                      # FastAPI server (dùng để control camera/pipeline qua HTTP)
└── STARTUP_GUIDE.md             # Hướng dẫn setup và run từ A-Z cho người mới
```

---

## 3. 🤖 Kiến trúc AI & Pipeline 

Đây là một **Edge Computer Vision Pipeline**, KHÔNG phải LLM/RAG agent.
- **Model Detection:** YOLOv11n-face (TensorRT).
- **Tracker:** NvDCF (NVIDIA's nvtracker).
- **Model Recognition:** w600k_r50 (ArcFace/Glint360k - ONNX/TensorRT).

**Luồng xử lý (Architecture Flow):**
1. `stream_manager_nvinfer.py`: Dùng NVIDIA DeepStream decode video -> đưa qua nvinfer (YOLOv11n-face) -> dùng nvtracker theo dõi -> Probe function cắt (crop) khung hình chứa mặt kèm Bounding Box.
2. DeepStream push JPEG base64 của crop face (chỉ khi là face mới hoặc sau N giây) vào **Redis Queue** (`icare:frames`).
3. `redis_consumer_nvinfer.py`: Worker đọc liên tục từ Redis Queue -> Convert img -> Chạy Recognition model (`w600k_r50`) lấy embedding (512-dims vector).
4. Dùng vector search trên **Qdrant DB** (Threshold = 0.4) -> Nếu khoảng cách cosine gần -> Xác định người.
5. Gửi Real-time detection event thông qua **Redis PubSub** (`icare:detections`) đến Web Dashboard.
6. Ghi nhận cooldown vào Redis để chống spam check-in liên tục.

---

## 4. 🧠 Prompt & Agent Design
*(Dự án này thiên về nhận diện hình ảnh (Computer Vision) nên hiện tại chưa áp dụng LLM Agent hay Prompts. Mục này để ngỏ cho tương lai nếu tích hợp AI phân tích hành vi qua LLM/VLM).*

---

## 5. 🛠️ Tech Stack & Dependencies
- **Edge Framework:** NVIDIA DeepStream SDK 6.x, TensorRT 8.x.
- **Backend/Web:** Python 3.8+, FastAPI (Control API), Flask + Flask-SocketIO (Dashboard).
- **Vector DB:** Qdrant (Collection: `face-2`, metric: Cosine / 512 dims).
- **Message Broker:** Redis (List Queue + PubSub).
- **CV & AI Libs:** OpenCV, Numpy, InsightFace (Arcface backends).
- **Deployment:** Docker, nvidia-container-runtime, Docker Compose.

---

## 6. 📦 Data & Knowledge Base
- **Vector Store (Qdrant):** Lưu embedding Khuôn mặt đăng ký. 
- Cơ chế đăng ký (`register_face.py`): Dùng cơ chế **Multi-Point Embedding** (1 ảnh = 1 vector, mỗi người có thể có nhiều ảnh để tăng độ chuẩn xác ở các góc độ).
- Database Qdrant đang chạy container `icare_qdrant` ở port `6333`.

---

## 7. ⚙️ Cách chạy dự án

**(Xem chi tiết tại `STARTUP_GUIDE.md`)**

1. Khởi động hạ tầng:
```bash
docker-compose up -d
```
2. Mở 3 terminal riêng biệt (vì các pipeine này running foreground cho dễ debug):
- **Terminal 1 (DeepStream Pipeline):**
  `docker exec -it icare_deepstream python3 /app/deepstream/stream_manager_nvinfer.py`
- **Terminal 2 (AI Consumer & Recognition):**
  `docker exec -it icare_ai_consumer python3 /app/deepstream/redis_consumer_nvinfer.py`
- **Terminal 3 (Web Dashboard - SocketIO):**
  `docker exec -it icare_ai_consumer python3 /app/deepstream/dashboard.py`

3. **Dashboard Web:** Mở trình duyệt `http://<jetson_ip>:8888` để xem video 2x2 grid và realtime bounding boxes.
- *Lưu ý:* `dashboard.py` chạy trên môi trường `ai-consumer` container vì nó kết nối đến redis. Port `8888` được map qua `docker-compose.yml`.

---

## 8. ✅ Đã hoàn thành
- [x] Tích hợp YOLOv11n-face vào DeepStream (nvinfer).
- [x] Áp dụng nvtracker để tối ưu hóa, không crop mặt liên tục.
- [x] AI Consumer xử lý nhận diện (w600k_r50 TRT engine) mượt mà với Qdrant.
- [x] Chuyển đổi đăng ký mặt sang Multi-Point Embeddings (tăng accuracy).
- [x] Web Dashboard theo dõi Real-time với overlay bbox và attendance list (MJPEG + SocketIO).
- [x] Fix scale tọa độ bbox trên Dashboard (trả về đúng x,y,w,h so với DeepStream muxer resolution `1280x720`).

---

## 9. 🚧 Đang làm / Dang dở
- Tool `register_face.py` vẫn dùng Haar Cascade (CV2) để detect khi thêm ảnh gốc. Đôi khi detect trượt mặt (vd: góc nghiêng) -> Đang cân nhắc rewrite cái này cho nó query trực tiếp YOLO từ `face_model.py`.

---

## 10. 📋 TODO — Việc cần làm tiếp theo
1. **[Medium] Tự động hóa Startup (Auto-start)**
   - Mô tả: Hiện tại vẫn đang phải exec thủ công 3 terminal. Cần cấu hình Supervisor / shell script trong CMD của Dockerfile để nó tự run Background cả Manager, Consumer và Dashboard.
   - File liên quan: `docker-compose.yml`, `deepstream/Dockerfile`, `start.sh` (cần tạo mới).
2. **[High] Cải tiến Tool Đăng Ký Khuôn Mặt (`register_face.py`)**
   - Mô tả: Thay thế dlib/haar_cascade bằng RetinaFace hoặc YOLOv11n-face thông qua class `Detector` (`core/face_model.py`) để crop mặt chuẩn xác hơn trước khi extract embedding.
   - File liên quan: `deepstream/register_face.py`, `core/face_model.py`.
3. **[Low] Tích hợp Ghi Attendance qua Backend (API)**
   - Mô tả: Gửi requests POST chứa check-in event đến server HR trung tâm. `redis_consumer_nvinfer.py` hiện đã ghi log nhưng chưa call API.

---

## 11. ⚠️ Những điều QUAN TRỌNG cần biết
- **BBox Format:** Pipeline DeepStream (`stream_manager_nvinfer.py`) đọc BBox dưới dạng `[x1, y1, x2, y2]`. Khi serialize bắn qua Redis, AI Consumer phải biến nó thành Dictionary `{x, y, w, h}` trước khi Publish lên SocketIO để Frontend (JS) scale cho đúng.
- **Scale tỷ lệ video:** BBox trên JS Dashboard được scale bằng tỷ lệ của `STREAM_WIDTH` / `STREAM_HEIGHT` (Fix ở mức 1280x720) so với thẻ `<canvas>`.
- **Cấu hình Container:** Container `icare_deepstream` cần cấp `shm_size: 2gb` để NvBufSurface của Jetson không bị crash lúc chia sẻ memory. GPU chỉ có 1 trên Jetson.

---

## 12. 🧪 Kết quả thử nghiệm & Quan sát
- **Kinh nghiệm NVTracker:** Dùng nvtracker giúp giảm 90% load cho AI Consumer vì chỉ push event vào queue ở Frame đầu tiên phát hiện track mới, và update lại sau MỖI 10 GIÂY.
- **Phương án Multi-Point Registration:** Đã thử nghiệm Average 1-vector-per-person nhưng fail mạnh (nhiễu noise do ảnh chất lượng kém). Lưu hẳn 10 vector cho 10 góc ảnh của ông A (Qdrant lưu Point ID + payload `{name: "A"}`) mang lại FR Score cao vượt trội. Threshold tối ưu cho mô hình đang là `0.4`.

---

## 13. 🔗 Các file quan trọng nhất
1. `deepstream/stream_manager_nvinfer.py`: Trái tim thu nhận luồng stream, handle DeepStream C++ binding qua Gstreamer Python (pyds).
2. `deepstream/redis_consumer_nvinfer.py`: Não bộ xử lý logic nhận diện mặt và check-in db.
3. `deepstream/dashboard.py` & `deepstream/templates/dashboard.html`: Component giao diện cho End-User theo dõi.
4. `docker-compose.yml`: Nắm giữ cách các services network/giao tiếp.
5. `STARTUP_GUIDE.md`: Mọi shell commands cách deploy, run, debug đều ở đây.
6. `services/vector_service.py`: Giao tiếp với Qdrant DB.

> 📅 Cập nhật lần cuối: 2026-03-26 09:47:01 +0700
