# 📏 iCare AI Edge — Project Rules

> Tất cả thay đổi trong dự án phải tuân thủ các luật dưới đây.
> Cập nhật lần cuối: 2026-05-13

---

## 1. Phạm vi dự án

- **Chỉ tập trung vào AI Edge** (`icare_ai_edge`): DeepStream pipeline, AI consumer, face recognition, logic chấm công.
- **Không sửa Backend (BE) và Frontend (FE)** trừ khi được yêu cầu rõ ràng.
- Mọi thay đổi phải đảm bảo AI Edge hoạt động **standalone** — không phụ thuộc vào BE/FE để chạy pipeline.

---

## 2. Kiến trúc & Code

### 2.1 Module boundaries
- **DeepStream pipeline** (`modules/deepstream/`): Chỉ chứa logic GStreamer, inference, probe. Không import consumer logic.
- **Consumer** (`modules/consumer/`): Chỉ chứa logic nhận diện, alignment, embedding, chấm công. Không import DeepStream.
- **Dashboard** (`modules/web_dashboard/`): Chỉ hiển thị, không xử lý AI logic.
- Giao tiếp giữa các module **chỉ qua Redis** (queue + pub/sub).

### 2.2 Không hardcode
- **Không hardcode IP** camera, server, Qdrant. Dùng `cameras.json` hoặc environment variables.
- **Không hardcode threshold, cooldown**. Dùng env vars với default values.
- **Không hardcode batch-size** trong tên engine file. Để DeepStream tự tìm hoặc dùng dynamic batch.

### 2.3 Model files
- ONNX models: `models/onnx/<model_name>/`
- TRT engines: `models/trt-engines/<model_name>/`
- **Không commit model files vào git**. Dùng `.gitignore`.
- Khi thay đổi model, ghi rõ trong commit message: model nào, version, input/output dims.

---

## 3. Face Recognition Pipeline

### 3.1 Luồng bắt buộc
Mọi face trước khi đưa vào ArcFace (w600k_r50) **phải qua alignment**:

```
Face detect → Landmark 5 điểm → Affine align → 112×112 → ArcFace embedding
```

- **Không được** resize thẳng bbox crop sang 112×112 mà không align.
- Registration script và inference pipeline phải dùng **cùng preprocessing** (cùng landmark detector, cùng alignment, cùng normalization).

### 3.2 Embedding consistency
- Embedding phải được **L2 normalize** trước khi lưu vào Qdrant và trước khi search.
- Preprocessing: `pixel / 255.0`, RGB color order (`swapRB=True`).
- Qdrant collection dùng **Cosine distance**.

### 3.3 Registration ↔ Inference phải đồng nhất
| Bước | Registration | Inference |
|------|-------------|-----------|
| Face detect | Cùng detector | Cùng detector |
| Landmark | Cùng model | Cùng model |
| Align | Cùng affine template | Cùng affine template |
| Preprocess | pixel/255, RGB | pixel/255, RGB |
| Embedding | w600k_r50 | w600k_r50 |
| Normalize | L2 | L2 |

**Vi phạm rule này = accuracy giảm nghiêm trọng.**

---

## 4. Chấm công (Attendance Logic)

### 4.1 Cooldown
- Mỗi người chỉ được ghi nhận **1 lần trong CHECKIN_COOLDOWN giây** cho cùng meeting.
- Cooldown dùng Redis SETNX (atomic).
- Default: 60 giây.

### 4.2 Threshold
- Cosine similarity ≥ `RECOGNITION_THRESHOLD` mới tính là nhận diện thành công.
- Default: 0.4 (sẽ điều chỉnh sau khi có alignment).
- **Không được** hạ threshold xuống dưới 0.3 để "fix" accuracy — phải fix ở pipeline.

### 4.3 Track management
- Dùng `(camera_id, track_id)` làm key.
- Track stale timeout: xóa track nếu không thấy trong `TRACK_STALE_TIMEOUT` giây.
- Không gửi embedding cho track đã được nhận diện thành công (giảm load).

---

## 5. DeepStream Pipeline

### 5.1 Pipeline structure
```
sources → nvstreammux → nvinfer (PGIE) → nvtracker → [probe] → tiler → OSD → encoder → RTSP
```

### 5.2 Camera management
- Camera config trong `src/configs/cameras.json`.
- Camera có `is_active: false` sẽ bị skip.
- Khi thêm/bớt camera, **không được yêu cầu rebuild TRT engine** (dùng dynamic batch hoặc max batch).

### 5.3 RTSP output
- Output tại port 8554, path `/ds-output`.
- Resolution: 1920×1080 (tiled 2×2).
- Codec: H264, bitrate 4Mbps.

---

## 6. Docker & Deployment

### 6.1 Container
- Tất cả chạy trong 1 container `icare_deepstream` (entrypoint quản lý 3 process).
- Redis chạy container riêng `icare_redis`.
- GPU runtime: `nvidia`, privileged mode.

### 6.2 Environment variables
Mọi config quan trọng phải đọc từ env:

| Variable | Default | Mô tả |
|----------|---------|-------|
| `REDIS_HOST` | redis | Redis hostname |
| `REDIS_PORT` | 6379 | Redis port |
| `QDRANT_URL` | http://192.168.1.40:6333 | Qdrant server |
| `RECOGNITION_THRESHOLD` | 0.4 | Min cosine similarity |
| `CHECKIN_COOLDOWN` | 60.0 | Seconds between check-ins |
| `STREAM_WIDTH` | 1280 | Stream resolution |
| `STREAM_HEIGHT` | 720 | Stream resolution |
| `LOG_LEVEL` | INFO | Logging level |

### 6.3 Health check
- Dashboard phải expose `/health` endpoint.
- Entrypoint monitor loop kiểm tra health mỗi 30 giây.
- Max restart attempts: 5. Sau đó dừng hoàn toàn.

---

## 7. Git & Version Control

### 7.1 Branch
- **Branch chính**: `dev_ds_3`
- **Không force push** trừ khi có lý do đặc biệt và được xác nhận.
- Commit message rõ ràng: `feat:`, `fix:`, `refactor:`, `docs:`.

### 7.2 Không commit
- Model files (`.engine`, `.onnx` lớn)
- `.env` (chứa secrets)
- `__pycache__/`, `.pyc`
- Log files

---

## 8. Testing & Verification

- Mọi thay đổi pipeline phải test trên Jetson thực tế (không chỉ PC).
- Khi thay đổi preprocessing: so sánh embedding similarity trước/sau.
- Khi thay đổi model: chạy `register_face.py --check` để verify.
- Log FPS và recognition rate trước/sau mỗi thay đổi lớn.
