# 🧠 iCare AI Edge — Project Context (Bối cảnh Dự án)

Tài liệu này đóng vai trò là "bộ nhớ hệ thống" chứa toàn bộ thông tin kiến trúc, cấu trúc thư mục thực tế, luồng dữ liệu và thiết kế tối ưu của dự án **iCare AI Edge** ở chế độ **Standalone (Chạy Độc Lập)** trên thiết bị biên. Các AI Agent hoặc lập trình viên khi làm việc với repository này cần đọc file này đầu tiên để nắm rõ bối cảnh hệ thống.

---

## 1. 🎯 Mục tiêu dự án
* **Bài toán**: Nhận diện khuôn mặt và điểm danh thời gian thực từ nhiều luồng camera (hoặc tệp video cục bộ) chạy tối ưu trên thiết bị biên **NVIDIA Jetson AGX Xavier / Orin**.
* **Ràng buộc Standalone**: 
  * Hệ thống hoạt động độc lập trọn vẹn trực tiếp trên thiết bị Jetson. 
  * Loại bỏ hoàn toàn sự phụ thuộc vào Backend API trung tâm (cổng `8000`) và Frontend React bên ngoài.
  * Chỉ kết nối duy nhất đến **Qdrant Vector DB** tại địa chỉ mạng nội bộ `http://192.168.1.40:6333` (hoặc cấu hình tùy ý qua `.env`).
* **Input**: Các luồng RTSP từ IP Camera hoặc tệp video cục bộ (`file:///...`).
* **Output**:
  * Nhận diện khuôn mặt của nhân sự trong khung hình.
  * Hiển thị bảng điểm danh thời gian thực và quản lý khuôn mặt thông qua Web Dashboard cục bộ trên cổng `8888`.
  * Vẽ tên OSD (On-Screen Display) trực tiếp lên luồng video RTSP đầu ra (`rtsp://localhost:8554/ds-output`).

---

## 🗂️ 2. Cấu trúc Thư mục Modularized

Dự án đã được tái cấu trúc thành dạng mô-đun hóa gọn gàng trong thư mục `src/` nhằm dễ dàng quản lý và phát triển:

```text
icare_ai_edge/
├── docker/                       # Dockerfiles cấu hình môi trường
│   └── Dockerfile.deepstream     # Image DeepStream + ArcFace + Web Dashboard
├── models/                       # Chứa weights (.onnx, .engine) - Bị gitignore
│   ├── onnx/                     # YOLOv11n-face ONNX & ArcFace w600k_r50 ONNX
│   └── trt-engines/              # TensorRT engines đã compiled cho GPU Jetson
├── test_faces/                   # Ảnh các nhân sự dùng để đăng ký khuôn mặt
├── src/                          # Thư mục mã nguồn chính
│   ├── entrypoint.py             # Entrypoint hợp nhất (Process Manager)
│   ├── configs/                  # File cấu hình trung tâm
│   │   ├── cameras.json          # Cấu hình danh sách camera (RTSP / local file)
│   │   └── config.py             # Parser config từ .env và validate
│   ├── core/                     # Logic AI Models cơ bản
│   │   └── model_zoo/            # ArcFace backend execution (ONNX / TensorRT)
│   ├── modules/                  # Các mô-đun thành phần chính của Edge
│   │   ├── common/               # Tiện ích dùng chung (Logger, metrics)
│   │   ├── consumer/             # AI Consumer (Đọc Redis -> Search Qdrant -> Điểm danh)
│   │   │   ├── redis_consumer.py # Logic sliding window điểm danh 3/5
│   │   │   └── vector_service.py # Helper kết nối Qdrant DB (upsert, delete, search)
│   │   ├── deepstream/           # DeepStream C++ bindings Pipeline
│   │   │   ├── components/       # Camera source manager, metadata parser
│   │   │   ├── configs/          # Cấu hình nvinfer (YOLOv11n-face), nvtracker
│   │   │   ├── core/             # Pipeline builder & Gstreamer setup
│   │   │   ├── integrations/     # Redis publisher (đẩy crop face vào Redis)
│   │   │   └── main.py           # DeepStream Engine launcher
│   │   └── web_dashboard/        # Flask Web Dashboard cục bộ
│   │       ├── templates/        # Giao diện HTML của dashboard
│   │       ├── static/           # CSS & JS dynamic socket client
│   │       └── app.py            # Flask app + RTSP reader + SocketIO + Redis listener
│   └── scripts/                  # Các CLI scripts quản lý hệ thống
│       └── register_face.py      # Script CLI đăng ký khuôn mặt (Average Embedding)
├── docker-compose.yml            # Khởi chạy 2 service: icare_redis & icare_deepstream
└── STARTUP_GUIDE.md              # Hướng dẫn setup và demo trọn gói trên Jetson
```

---

## 🤖 3. Kiến trúc AI & Luồng dữ liệu Standalone

Hệ thống được thiết kế theo mô hình **Sự kiện không đồng bộ (Asynchronous Event-driven)** thông qua Redis làm trung gian truyền tải để GPU DeepStream không bị nghẽn:

```mermaid
graph TD
    A[Camera RTSP / File Video] -->|Luồng Frame| B(DeepStream Pipeline)
    B -->|Detect YOLOv11 & Track nvtracker| C{Face Mới / Cooldown?}
    C -->|Có| D[sgie ArcFace Extractor]
    D -->|Embedding Vector 512| E[Redis Queue icare:frames]
    E -->|Pop| F(AI Consumer Worker)
    F -->|Query Vector Search| G[(Qdrant DB - Port 6333)]
    G -->|Result ID + Score| F
    F -->|Logic Sliding Window 3/5| H{Xác nhận Confirmed?}
    H -->|Đúng| I[Redis Stream attendance:events]
    H -->|Cập nhật tên| J[Redis Hash icare:track_names]
    F -->|Publish Real-time| K[Redis Pub/Sub icare:detections]
    K -->|SocketIO| L[Web Dashboard - Port 8888]
    J -->|Đồng bộ OSD mỗi 0.5s| B
```

### Chi tiết Luồng xử lý OSD (On-Screen Display)
* DeepStream pipeline trích xuất khuôn mặt, gửi embedding kèm `track_id` vào Redis queue.
* AI Consumer đọc queue, tìm kiếm Qdrant, nếu khớp danh tính sẽ cập nhật tên người tương ứng với `track_id` vào **Redis Hash** `icare:track_names`.
* DeepStream chạy một thread background định kỳ mỗi `0.5` giây đọc từ Redis Hash này để cập nhật nhãn tên hiển thị trực tiếp lên khung hình (OSD overlay), giúp giảm thiểu độ trễ hiển thị tên.

---

## ⚡ 4. Logic Điểm danh Sliding Window 3/5 tối ưu

Để tránh các sai số nhận diện sai lệch góc hoặc nhấp nháy (flickering), hệ thống áp dụng cơ chế **Cửa sổ trượt (Sliding Window)** với các đặc điểm:
* Mọi track ID của khuôn mặt sẽ được lưu lịch sử nhận diện 5 frame gần nhất: `history: List[dict]`.
* Ngưỡng khớp thành công cho từng frame đơn lẻ từ Qdrant được định nghĩa qua `RECOGNITION_THRESHOLD` (mặc định là `0.4` do đặc thù mô hình ArcFace thực tế đạt độ tương đồng $0.40 \rightarrow 0.45$ đối với ảnh thiết bị biên).
* **Điều kiện Confirmed**: Khi có ít nhất **3 trong 5 frame liên tiếp** của cùng một track ID khớp với một nhân sự cụ thể (`top_uuid`).
* **Bỏ qua ngưỡng avg_score >= 0.50**: Loại bỏ hoàn toàn điều kiện kiểm tra điểm trung bình >= 0.50 cho các frame khớp thành công để tăng độ nhạy điểm danh thực tế mà vẫn bảo đảm độ tin cậy danh tính nhờ ràng buộc tần suất xuất hiện 3/5.
* **Ghi nhận sự kiện**: Ngay khi được xác nhận danh tính, hệ thống sẽ kiểm tra cooldown chấm công trong Redis (mặc định 60 giây). Nếu đã hết cooldown, gửi một sự kiện điểm danh nguyên tử vào Redis Stream `attendance:events`.

---

## 🛠️ 5. Tech Stack & Công nghệ tích hợp
* **Edge Framework**: NVIDIA DeepStream SDK 6.x (bindings Python `pyds`), TensorRT 8.x.
* **Model Detection**: YOLOv11n-face (TensorRT FP16 engine).
* **Tracker**: NvDCF (NVIDIA Data Association Tracker).
* **Model Recognition**: ArcFace `w600k_r50` (TensorRT FP16 engine).
* **Message Broker & Cache**: Redis 7-alpine (Queue, Pub/Sub, Streams, Hash).
* **Vector DB**: Qdrant DB 1.16.3 (`face-2` collection, metric Cosine, 512 dimensions).
* **Dashboard & Portal**: Flask + Flask-SocketIO + OpenCV (RTSP Mjpeg viewer).

---

## ⚠️ 6. Những lưu ý QUAN TRỌNG khi Demo
1. **Camera giả lập (Video File)**: Khuyên dùng giao thức `file:///app/test_faces/demo.mp4` trong `cameras.json` để demo mượt mà 100% không phụ thuộc camera thực.
2. **Qdrant URL**: Phải luôn được cấu hình qua biến môi trường `QDRANT_URL` hoặc tệp `.env` ở root. Dashboard và CLI Script `register_face.py` đã được tích hợp `load_dotenv` để luôn kết nối đúng địa chỉ Qdrant của bạn.
3. **Quản lý khuôn mặt trực tiếp**: Mọi hành động thêm mặt mới (ArcFace trích xuất lưu vào Qdrant) hay xóa mặt đều có thể thao tác trực tiếp trên giao diện Dashboard hoặc CLI của container `icare_deepstream`.
