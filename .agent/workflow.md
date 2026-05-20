# 🔄 iCare AI Edge — Development Workflow

> Quy trình phát triển và vận hành hệ thống AI Edge.
> Cập nhật lần cuối: 2026-05-13

---

## 1. Tổng quan luồng phát triển

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  1. NGHIÊN  │     │  2. PHÁT     │     │  3. TEST    │     │  4. DEPLOY   │
│     CỨU     │────►│     TRIỂN    │────►│   TRÊN      │────►│   TRÊN       │
│  (PC local) │     │  (PC local)  │     │   JETSON    │     │   JETSON     │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
  Đọc code            Sửa code            git pull             docker-compose
  Lên kế hoạch        Commit/push          docker build         up -d
  Prototype           Unit test            Chạy thử             Monitor logs
```

---

## 2. Workflow chi tiết

### Phase 1: Nghiên cứu & Lên kế hoạch

```
1. Xem xét code hiện tại
   └── Đọc pipeline.py, probe.py, redis_consumer.py
   └── Xem configs, models, docker-compose.yml

2. Xác định vấn đề
   └── Đọc logs từ Jetson
   └── Phân tích metrics (FPS, recognition rate)

3. Tạo implementation plan
   └── Viết plan rõ ràng, có open questions
   └── Xác nhận với team trước khi code
```

### Phase 2: Phát triển (trên PC)

```
1. Sửa code trên PC local
   └── Branch: dev_ds_3
   └── Tuân thủ rules.md

2. Test logic (nếu có thể)
   └── Test alignment module riêng
   └── Test embedding consistency

3. Commit & Push
   └── git add → git commit -m "feat/fix: ..." → git push origin dev_ds_3
```

### Phase 3: Test trên Jetson

```
1. Pull code mới
   └── ssh nvidia@192.168.1.51
   └── cd ~/Code/nhannh/icare_ai_edge
   └── git pull origin dev_ds_3

2. Rebuild (nếu cần)
   └── docker-compose down
   └── docker-compose up -d --build

3. Xem logs
   └── docker logs -f icare_deepstream

4. Kiểm tra
   └── Dashboard: http://192.168.1.51:8888
   └── RTSP: rtsp://192.168.1.51:8554/ds-output
   └── FPS > 0? Cameras connected? Recognition working?
```

### Phase 4: Deploy & Monitor

```
1. Xác nhận ổn định
   └── Chạy ít nhất 10 phút không crash
   └── FPS ổn định
   └── Recognition accuracy chấp nhận được

2. Monitor
   └── docker logs -f icare_deepstream
   └── Dashboard /api/status
   └── Health check: curl http://localhost:8888/health
```

---

## 3. Workflow AI Pipeline

### 3.1 Luồng xử lý Real-time (Runtime)

```
                    ┌──────────────────────────────────┐
                    │         JETSON DEVICE            │
                    │                                  │
 Camera 1 ─────┐    │  ┌─────────────────────────────┐ │
 Camera 2 ─────┤    │  │     DeepStream Pipeline     │ |
 Camera 3 ─────┤─── ┼─►│  YOLO Face Detect           │ │──► RTSP Output
 Camera 4 ─────┘    │  │  NvDCF Tracker              │ │    :8554/ds-output
                    │  │  Probe: crop face             │   │
                    │  └──────────┬────────────────────┘   │
                    │             │ Redis Queue            │
                    │             │ (face crops)           │
                    │  ┌──────────▼────────────────────┐   │
                    │  │     AI Consumer                │  │
                    │  │  1. Decode face crop           │  │
                    │  │  2. Landmark detection         │  │
                    │  │  3. Face alignment             │  │
                    │  │  4. ArcFace embedding          │  │
                    │  │  5. Qdrant search              │  │──► Qdrant
                    │  │  6. Cooldown check             │  │    (192.168.1.40:6333)
                    │  │  7. Publish attendance         │  │
                    │  └──────────┬────────────────────┘   │
                    │             │ Redis Pub/Sub          │
                    │  ┌──────────▼────────────────────┐   │
                    │  │     Web Dashboard (:8888)      │  │──► Browser
                    │  │  - 2×2 Camera grid             │  │
                    │  │  - Attendance list             │  │
                    │  └────────────────────────────────┘  │
                    └──────────────────────────────────────┘
```

### 3.2 Luồng Đăng ký Khuôn mặt

```
Admin chuẩn bị ảnh
    │
    ▼
test_faces/
├── nguyen_van_a/
│   ├── front.jpg       ← ảnh chụp thẳng
│   ├── left.jpg        ← ảnh nghiêng trái
│   └── right.jpg       ← ảnh nghiêng phải
├── tran_van_b/
│   ├── photo1.jpg
│   └── photo2.jpg
    │
    ▼
docker exec -it icare_deepstream \
  python3 src/scripts/register_face.py --all /app/test_faces
    │
    ▼
Với MỖI ảnh:
  1. Detect face (SCRFD/Haar)
  2. Detect 5 landmarks
  3. Align face → 112×112
  4. ArcFace embedding → 512-dim vector
  5. L2 normalize
    │
    ▼
Average tất cả embedding của 1 người → 1 vector đại diện
    │
    ▼
Upsert vào Qdrant (collection: face-2, Cosine distance)
    │
    ▼
Xong! Người này sẵn sàng được nhận diện.
```

### 3.3 Luồng Nhận diện & Chấm công

```
Frame từ camera
    │
    ▼
YOLO detect: tìm face bounding box
    │
    ▼
Tracker: gán track_id (để không xử lý lại cùng 1 người mỗi frame)
    │
    ▼
Probe: crop face từ frame buffer
    │
    ├── Nếu track mới hoặc cần update → gửi vào Redis queue
    └── Nếu track đã xử lý gần đây → skip (tiết kiệm compute)
    │
    ▼
Consumer nhận face crop:
    │
    ├── Landmark detect → 5 điểm (2 mắt, mũi, 2 khóe miệng)
    ├── Align face → affine transform → 112×112
    ├── ArcFace embedding → 512-dim vector → L2 normalize
    ├── Qdrant search → tìm vector gần nhất
    │
    ├── Score >= THRESHOLD (0.4)?
    │   ├── YES → Nhận diện thành công
    │   │   ├── Cooldown check: đã check-in gần đây?
    │   │   │   ├── NO → GHI NHẬN ĐIỂM DANH ✅
    │   │   │   │   ├── Publish to Redis (icare:attendance)
    │   │   │   │   ├── HSET track name cho OSD overlay
    │   │   │   │   └── Publish detection event cho Dashboard
    │   │   │   └── YES → Skip (trong cooldown) ⏭️
    │   │   │
    │   └── NO → Unknown face 👤
    │       └── Log + skip
```

---

## 4. Workflow Debug & Troubleshooting

### 4.1 Camera không kết nối

```
Kiểm tra:
  1. ping 192.168.1.6/7/8/9 từ Jetson
  2. ffprobe rtsp://admin:admin@192.168.1.X:554/unicaststream/1
  3. Xem cameras.json có đúng IP không
  4. Docker network có bridge đúng không

Fix:
  - Sửa IP trong cameras.json
  - docker-compose restart
```

### 4.2 FPS = 0

```
Kiểm tra:
  1. docker logs icare_deepstream | grep "PLAYING"
  2. Có thấy "Pipeline error from 'source'" không?
  3. nvidia-smi → GPU có đang bị full không?

Fix:
  - Restart: docker-compose down && docker-compose up -d
  - Nếu model engine lỗi: xóa .engine file, để TRT tự rebuild
```

### 4.3 Recognition accuracy thấp

```
Kiểm tra:
  1. register_face.py --check /app/test_faces → xem pairwise similarity
  2. Registration có dùng cùng preprocessing với inference không?
  3. Face có được align trước khi embedding không?

Fix:
  - Đảm bảo alignment pipeline đồng nhất
  - Thêm nhiều ảnh góc khác nhau khi register
  - Tăng ảnh chất lượng (sáng, rõ, nhiều góc)
  - Điều chỉnh RECOGNITION_THRESHOLD
```

### 4.4 Redis connection refused

```
Kiểm tra:
  1. docker ps | grep redis
  2. docker logs icare_redis

Fix:
  - docker-compose restart redis
  - Kiểm tra memory: docker stats icare_redis
```

---

## 5. Workflow Thêm/Bớt Camera

```
1. Sửa src/configs/cameras.json
   └── Thêm/xóa entry, đặt is_active: true/false

2. Commit & push
   └── git add → git commit → git push

3. Trên Jetson: pull & restart
   └── git pull origin dev_ds_3
   └── docker-compose restart deepstream

4. Xác nhận
   └── docker logs -f icare_deepstream
   └── Xem cameras mới có PLAYING không
```

> ⚠️ **Lưu ý**: Nếu dùng static batch TRT engine, thêm/bớt camera cần rebuild engine (~5-10 phút). Sau khi chuyển sang dynamic batch sẽ không cần.

---

## 6. Workflow Cập nhật Model AI

```
1. Chuẩn bị model mới
   └── ONNX file đặt vào models/onnx/<model_name>/
   └── Ghi rõ input dims, output dims

2. Convert sang TRT (trên Jetson)
   └── /usr/src/tensorrt/bin/trtexec \
         --onnx=model.onnx \
         --saveEngine=model.engine \
         --fp16

3. Cập nhật config
   └── Sửa config_infer_primary_xxx.txt hoặc config_infer_secondary_xxx.txt
   └── Đảm bảo batch-size, input dims, output dims khớp

4. Test
   └── docker-compose restart deepstream
   └── Xem logs → model loaded OK?
   └── Test recognition accuracy

5. Commit
   └── Commit config changes (KHÔNG commit .engine file)
   └── Document: model version, accuracy, changes
```

---

## 7. Thứ tự khởi động

```
1. Redis         ← khởi động đầu tiên (health check)
2. DeepStream    ← đợi Redis ready, warm-up 10s
3. AI Consumer   ← đợi DeepStream ready
4. Dashboard     ← cuối cùng

Tất cả được quản lý bởi entrypoint.py (auto-start + auto-restart)
```

**Thứ tự tắt (ngược lại):**
```
1. Dashboard     ← SIGTERM
2. Consumer      ← SIGTERM
3. DeepStream    ← SIGTERM (timeout 15s → SIGKILL)
4. Redis         ← docker-compose down
```
