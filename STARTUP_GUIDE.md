# iCare AI Edge - Hướng dẫn Khởi chạy & Demo Standalone

Tài liệu này hướng dẫn cách cài đặt, cấu hình và khởi chạy toàn bộ hệ thống iCare AI Edge ở chế độ **Standalone (Chạy Độc Lập)** trực tiếp trên thiết bị **NVIDIA Jetson** kết hợp với **Qdrant DB** nội bộ. Hệ thống đã loại bỏ hoàn toàn sự phụ thuộc vào Backend cũ (cổng `8000`) và Frontend React bên ngoài.

---

## 🏗️ Kiến trúc Standalone
Cấu trúc hệ thống chạy trên Jetson bao gồm 3 cấu phần chính được đóng gói trong **01 Container duy nhất** mang tên `icare_deepstream`:
1. **DeepStream Engine**: Decode luồng video (hoặc file video cục bộ), chạy mô hình phát hiện khuôn mặt YOLOv11n-face (TensorRT), tracking (NvDCF tracker) và trích xuất embedding trực tiếp bằng sgie (ArcFace `w600k_r50`).
2. **AI Consumer**: Nhận embedding từ Redis queue, truy vấn Qdrant DB để tìm kiếm danh tính (logic sliding window khớp 3/5 frame liên tiếp, bỏ qua ngưỡng avg_score >= 0.50) và đẩy kết quả điểm danh về Redis Stream.
3. **Web Dashboard**: Giao diện quản lý Flask hiển thị luồng video OSD real-time, danh sách điểm danh và bảng điều khiển quản lý khuôn mặt (đăng ký mặt mới bằng ArcFace SDK, xem danh sách và xóa khuôn mặt trực tiếp từ Qdrant).

---

## ⚙️ Bước 1: Chuẩn bị Môi trường & Build Engine (Một lần duy nhất)

### 1. Tối ưu hóa hiệu năng Jetson
Để hệ thống đạt FPS cao nhất và xử lý mượt mà:
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 2. Sửa đổi cấu hình File `.env`
Đảm bảo file `.env` ở thư mục root có cấu hình chính xác địa chỉ Qdrant DB nội bộ:
```env
QDRANT_URL=http://192.168.1.40:6333
QDRANT_API_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.2O2uo3bJdcDOPfuhydrBw2Tt04hC-j4XCYD13GE4FW0
REDIS_HOST=redis
REDIS_PORT=6379
RECOGNITION_THRESHOLD=0.4
CHECKIN_COOLDOWN=60.0
```

### 3. Build YOLO & ArcFace TensorRT Engines (Nếu chưa thực hiện)
```bash
# YOLOv11n-face Detection Engine
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/yolov11n-face/yolov11n-face.onnx \
  --saveEngine=models/onnx/yolov11n-face/yolov11n-face.onnx_b4_gpu0_fp16.engine \
  --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:8x3x640x640

# ArcFace w600k_r50 L2 Norm Engine
pip install onnx onnx-graphsurgeon
python3 scripts/onnx_add_norm.py \
  --input models/onnx/w600k_r50/w600k_r50.onnx \
  --output models/onnx/w600k_r50/w600k_r50_norm.onnx

/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/w600k_r50/w600k_r50_norm.onnx \
  --saveEngine=models/trt-engines/w600k_r50/w600k_r50.engine \
  --fp16 \
  --minShapes=input.1:1x3x112x112 \
  --optShapes=input.1:4x3x112x112 \
  --maxShapes=input.1:8x3x112x112
```

---

## 📽️ Bước 2: Cấu hình Camera Demo (RTSP hoặc File Video Cục Bộ)

Để demo mượt mà và ổn định 100% không phụ thuộc vào chất lượng mạng nội bộ hoặc IP Camera, bạn nên sử dụng **chế độ giả lập camera bằng tệp video cục bộ**.

1. Chuẩn bị 1 tệp video test định dạng `.mp4` (ví dụ: `demo.mp4`) chứa khuôn mặt rõ nét của các nhân sự cần điểm danh.
2. Đặt file đó vào thư mục `test_faces/demo.mp4`.
3. Mở file [src/configs/cameras.json](file:///D:/Project/icare/icare_ai_edge/src/configs/cameras.json) và cấu hình nguồn camera sử dụng giao thức `file://` như sau:

```json
{
    "cameras": [
        {
            "id": 1,
            "name": "Camera Demo Local",
            "rtsp_url": "file:///app/test_faces/demo.mp4",
            "meeting_id": 1,
            "is_active": true
        }
    ]
}
```
*Lưu ý: Bạn cũng có thể dùng link RTSP camera IP thực tế nếu đường truyền ổn định.*

---

## 🚀 Bước 3: Khởi động Toàn bộ Hệ thống qua Docker Compose

Nhờ **Unified Entrypoint**, bạn chỉ cần gõ duy nhất một lệnh để khởi động toàn bộ hệ thống. Toàn bộ DeepStream, AI Consumer và Web Dashboard sẽ tự động liên kết và chạy song song:

```bash
# Khởi động dịch vụ trong background
docker-compose up -d --build

# Theo dõi log hoạt động của hệ thống
docker logs icare_deepstream -f
```

Hệ thống sẽ khởi chạy theo thứ tự:
1. `icare_redis` khởi động và sẵn sàng nhận message.
2. `icare_deepstream` khởi động và kết nối đến Redis.
3. Chạy DeepStream Pipeline để decode luồng camera -> chạy AI nhận diện khuôn mặt -> ghi nhận tên vào OSD screen.
4. Chạy AI Consumer trong background để liên tục truy vấn Qdrant DB và thực hiện logic điểm danh 3/5.
5. Chạy Web Dashboard trên cổng `8888`.

---

## 👤 Bước 4: Đăng ký Khuôn mặt Nhân sự vào Qdrant

Chuẩn bị thư mục chứa hình ảnh nhân sự tại `test_faces/` (mỗi folder con là tên của một người, chứa các ảnh chân dung rõ mặt góc chính diện/góc nghiêng để tăng độ chính xác):
```
test_faces/
├── NhanNH/
│   ├── image1.jpg
│   └── image2.jpg
├── DatPQ/
│   └── selfie.jpg
```

Thực hiện đăng ký trực tiếp bằng cách thực thi CLI bên trong container `icare_deepstream` (thông tin vector trung bình 512-dims sẽ được đẩy thẳng vào Qdrant):

```bash
# 1. Đăng ký TẤT CẢ các nhân sự có trong thư mục test_faces
docker exec -it icare_deepstream python3 src/scripts/register_face.py --all /app/test_faces

# 2. Đăng ký lẻ 1 người cụ thể
docker exec -it icare_deepstream python3 src/scripts/register_face.py --person /app/test_faces/NhanNH

# 3. Xem danh sách toàn bộ khuôn mặt đã đăng ký thành công trên Qdrant
docker exec -it icare_deepstream python3 src/scripts/register_face.py --list

# 4. Kiểm tra chất lượng ảnh và độ tương đồng giữa các ảnh đăng ký (Cosine Similarity)
docker exec -it icare_deepstream python3 src/scripts/register_face.py --check /app/test_faces/NhanNH

# 5. Xóa một khuôn mặt khỏi Qdrant theo ID (UUID lấy từ lệnh --list)
docker exec -it icare_deepstream python3 src/scripts/register_face.py --delete <FACE_UUID>
```

---

## 🖥️ Bước 5: Truy cập Web Dashboard & Thực hiện Demo

Mở trình duyệt Web trên máy tính của bạn và truy cập:
```
http://<jetson_ip>:8888
```

Giao diện Web Dashboard Standalone hỗ trợ đầy đủ các tính năng:
1. **Real-time Video Feed (Bên Trái)**: Hiển thị luồng camera thời gian thực được vẽ bounding box và tracking ID trực tiếp bằng GPU DeepStream.
2. **Real-time Attendance List (Bên Phải)**: Bảng thống kê danh sách điểm danh được cập nhật ngay lập tức (không cần load lại trang) qua Redis Pub/Sub:
   * Hiển thị Tên nhân sự, Camera ghi nhận, Thời gian xuất hiện đầu tiên, và Độ chính xác cao nhất (FR Score).
   * **Logic Sliding Window 3/5**: Hệ thống sẽ chỉ ghi nhận điểm danh chính thức và gửi sự kiện khi nhân sự đó khớp danh tính ít nhất **3 trong 5 frame liên tiếp** của cùng một track ID để triệt tiêu nhiễu và sai số góc nghiêng. Bỏ hoàn toàn ngưỡng `avg_score >= 0.50` cũ do độ chính xác ArcFace thực tế dao động từ 0.40 đến 0.45.
3. **Quản lý Khuôn mặt Trực quan (Tab Face Management)**:
   * Cho phép xem danh sách nhân sự đã đăng ký trên Qdrant DB.
   * Nhấn nút **Delete** để xóa người đó khỏi Qdrant.
   * Thêm người mới bằng cách nhập **Tên** và tải ảnh lên. Hệ thống sẽ tự động chạy SDK nhận diện ArcFace ngay trên Jetson, trích xuất embedding và đẩy thẳng vào Qdrant `face-2` collection.
