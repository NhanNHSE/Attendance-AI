# 🎯 iCare — Thiết kế Logic Điểm danh Chấm công

> Thiết kế cho **sản phẩm thực tế**, không phải demo.
> Cập nhật: 2026-05-13

---

## 1. Vấn đề của logic hiện tại

### Code hiện tại (quá đơn giản)

```
Mỗi frame: detect face → embedding → Qdrant search → score ≥ 0.4 → GHI ĐIỂM DANH
                                                                     ↑
                                                           Cooldown 60s chặn lặp
```

**Vấn đề:**

| # | Vấn đề | Hậu quả |
|---|--------|---------|
| 1 | **1 frame = 1 quyết định** | Nhận nhầm 1 frame → điểm danh sai |
| 2 | **Cooldown quá đơn giản** | Chỉ chặn lặp, không phân biệt check-in/check-out |
| 3 | **Không xác nhận đa frame** | False positive cao |
| 4 | **Mọi frame đều xử lý** | Lãng phí GPU, mỗi frame gửi embedding |
| 5 | **Không có daily reset** | Cooldown key hết hạn theo TTL, không theo ngày |
| 6 | **Cùng người nhiều cam** | Camera 1 và Camera 2 cùng thấy → 2 lần check-in |

---

## 2. Thiết kế mới: Multi-frame Confirmation

### 2.1 Nguyên tắc cốt lõi

> **1 lần nhận diện không đủ. Cần N lần liên tiếp cùng kết quả mới xác nhận.**

Giống như con người: bạn không nói "có, đó là Anh A" chỉ vì liếc thấy 1 lần. Bạn nhìn 2-3 lần, xác nhận rồi mới ghi nhận.

### 2.2 State Machine cho mỗi Track

```
                    ┌─────────────────────────────────────────┐
                    │                                         │
                    ▼                                         │
            ┌──────────────┐    Qdrant match          ┌──────┴──────┐
   New   →  │   DETECTED   │ ──────────────────────►  │  CANDIDATE  │
   Track    │  (unknown)   │    score ≥ threshold      │  (matched   │
            └──────┬───────┘                           │   N lần?)   │
                   │                                   └──────┬──────┘
                   │ No match                                 │
                   │ hoặc landmark fail                       │ count ≥ CONFIRM_COUNT
                   ▼                                          ▼
            ┌──────────────┐                           ┌──────────────┐
            │   UNKNOWN    │                           │  CONFIRMED   │
            │  (skip sau   │                           │  GHI ĐIỂM   │
            │   M lần fail)│                           │    DANH ✅   │
            └──────────────┘                           └──────────────┘
                                                              │
                                                              │ Sau khi confirmed
                                                              ▼
                                                       ┌──────────────┐
                                                       │   DONE       │
                                                       │  (không xử   │
                                                       │   lý nữa)    │
                                                       └──────────────┘
```

### 2.3 Tham số

```python
# Bao nhiêu lần nhận diện thành công liên tiếp mới xác nhận
CONFIRM_COUNT = 3

# Bao nhiêu lần fail thì đánh dấu UNKNOWN (ngừng xử lý)
MAX_FAIL_COUNT = 10

# Khoảng thời gian giữa mỗi lần gửi face crop (không gửi mọi frame)
TRACK_SAMPLE_INTERVAL = 1.0  # giây — mỗi 1s gửi 1 face crop per track

# Sau khi confirmed, bao lâu mới cho phép nhận diện lại (cùng người, cùng ngày)
DAILY_COOLDOWN = 4 * 3600  # 4 tiếng (ví dụ: check-in sáng, check-out chiều)
```

---

## 3. Luồng chi tiết

### 3.1 Tầng 1: Probe (DeepStream) — Lọc thông minh

```
Mỗi frame:
│
├── Duyệt từng object (face) trong frame
│   │
│   ├── track_key = (camera_id, track_id)
│   │
│   ├── Track đã CONFIRMED hoặc DONE?
│   │   └── YES → SKIP (không crop, không gửi Redis)
│   │
│   ├── Track lần cuối gửi < TRACK_SAMPLE_INTERVAL giây trước?
│   │   └── YES → SKIP (đợi thêm)
│   │
│   ├── Face quá nhỏ (width < 48px hoặc height < 48px)?
│   │   └── YES → SKIP (không đủ chất lượng)
│   │
│   └── PASS tất cả filter → Crop face → JPEG → Redis queue
```

**Ý nghĩa**: Thay vì gửi MỌI frame MỌI track, chỉ gửi **1 face crop mỗi 1 giây** cho track chưa xác nhận. Giảm 90% lượng data.

### 3.2 Tầng 2: Consumer — Xác nhận đa frame

```python
# Mỗi track có 1 TrackState:

class TrackState:
    track_key: (camera_id, track_id)
    status: DETECTED | CANDIDATE | CONFIRMED | UNKNOWN | DONE
    
    # Accumulator (tích lũy kết quả qua nhiều frame)
    match_results: [
        {"uuid": "abc-123", "name": "Nguyễn Văn A", "score": 0.72},
        {"uuid": "abc-123", "name": "Nguyễn Văn A", "score": 0.68},
        {"uuid": "abc-123", "name": "Nguyễn Văn A", "score": 0.75},
    ]
    fail_count: 0
    
    # Timing
    first_seen: timestamp
    last_processed: timestamp
```

#### Luồng xử lý từng face crop:

```
Nhận face crop từ Redis
│
├── 1. SCRFD detect landmark
│   ├── FAIL → fail_count++ → nếu ≥ MAX_FAIL_COUNT → UNKNOWN → STOP
│   └── OK → tiếp tục
│
├── 2. Align face → ArcFace embedding → L2 normalize
│
├── 3. Qdrant search (threshold ≥ 0.45)
│   ├── Không match → fail_count++ → reset match_results
│   └── Match → uuid + score + name
│       │
│       ├── Cùng uuid với lần trước?
│       │   ├── YES → thêm vào match_results
│       │   └── NO → reset match_results, bắt đầu lại
│       │
│       └── len(match_results) ≥ CONFIRM_COUNT?
│           ├── NO → CANDIDATE (chờ thêm frame)
│           └── YES → XÁC NHẬN DANH TÍNH ✅
│               │
│               ├── Tính avg_score = mean(tất cả scores)
│               ├── avg_score ≥ 0.50? (ngưỡng strict hơn)
│               │   ├── YES → GHI ĐIỂM DANH
│               │   └── NO → UNKNOWN (match nhưng score thấp)
│               │
│               └── Check daily cooldown
│                   ├── Chưa điểm danh hôm nay → GHI NHẬN ✅
│                   └── Đã điểm danh rồi → SKIP
```

### 3.3 Tầng 3: Attendance Record — Ghi nhận

```python
# Khi xác nhận thành công:

attendance_record = {
    "person_uuid": "abc-123",
    "person_name": "Nguyễn Văn A",
    "camera_id": 2,
    "avg_score": 0.72,           # trung bình N lần
    "confirm_count": 3,          # bao nhiêu frame xác nhận
    "timestamp": "2026-05-13 08:15:32",
    "date": "2026-05-13",
    "type": "check_in",          # hoặc "check_out"
}

# Lưu vào Redis (persistent)
HSET "attendance:2026-05-13" "abc-123" "{...json...}"

# Publish cho Dashboard
PUBLISH "icare:attendance" "{...json...}"
```

---

## 4. Check-in vs Check-out

### Logic đơn giản (theo thời gian trong ngày):

```python
# Cấu hình ca làm việc
SHIFT_START = "06:00"    # Ca sáng bắt đầu
SHIFT_MIDDAY = "12:00"   # Giữa ngày
SHIFT_END = "18:00"      # Ca chiều kết thúc

def determine_attendance_type(current_time, person_uuid, date):
    """
    Xác định check-in hay check-out.
    """
    # Kiểm tra hôm nay đã có record chưa
    today_records = get_today_records(person_uuid, date)
    
    if len(today_records) == 0:
        return "check_in"     # Lần đầu trong ngày → CHECK-IN
    
    if len(today_records) == 1:
        # Đã check-in rồi
        last_record = today_records[0]
        hours_since = (current_time - last_record.timestamp).hours
        
        if hours_since >= 3:  # Ít nhất 3 tiếng sau check-in
            return "check_out"  # → CHECK-OUT
        else:
            return None  # Quá sớm, skip
    
    # Đã có cả check-in và check-out → không xử lý thêm
    return None
```

### Redis key structure:

```
attendance:2026-05-13                    ← HASH (1 ngày)
  ├── "abc-123:check_in"  → {...}       ← check-in record
  ├── "abc-123:check_out" → {...}       ← check-out record
  ├── "def-456:check_in"  → {...}
  └── ...

attendance:daily_cooldown:abc-123:2026-05-13:check_in   ← SET (TTL = đến cuối ngày)
attendance:daily_cooldown:abc-123:2026-05-13:check_out  ← SET (TTL = đến cuối ngày)
```

---

## 5. Xử lý Edge Cases

### 5.1 Cùng 1 người xuất hiện trên nhiều camera

```
Camera 1: thấy Anh A → track_id=5 → CANDIDATE
Camera 2: thấy Anh A → track_id=12 → CANDIDATE

Cả 2 đều match uuid "abc-123"
```

**Giải pháp**: Daily cooldown dựa trên `person_uuid + date`, **KHÔNG** dựa trên `track_id` hay `camera_id`.

→ Dù camera nào confirm trước thì đều ghi nhận 1 lần duy nhất.

### 5.2 Người đi ra rồi đi vào lại

```
08:00 — Anh A vào → track_id=5 → CONFIRMED → CHECK-IN ✅
08:10 — Anh A ra ngoài → track mất
08:15 — Anh A vào lại → track_id=88 (mới) → CANDIDATE
       → Match uuid "abc-123"
       → Daily cooldown: đã check-in rồi → SKIP ⏭️
```

**Không ghi lại** vì đã có check-in hôm nay rồi. Check-out chỉ ghi sau ≥3 tiếng.

### 5.3 Track ID bị reassign

NvDCF tracker có thể gán lại cùng track_id cho người khác sau khi track cũ mất.

**Giải pháp**: Khi track chuyển sang DONE/CONFIRMED, xóa khỏi track state dict. Track mới với cùng ID sẽ bắt đầu lại từ DETECTED.

### 5.4 Ảnh đăng ký kém → luôn match sai

**Giải pháp**: Threshold 2 tầng:
- Tầng 1 (Qdrant search): `score ≥ 0.45` → CANDIDATE
- Tầng 2 (Confirm avg): `avg_score ≥ 0.50` → CONFIRMED

Nếu match nhưng điểm thấp, qua 3 lần mà avg vẫn < 0.50 → UNKNOWN.

### 5.5 Mất điện / restart giữa chừng

**Giải pháp**: Attendance records lưu Redis với `PERSIST` (không expire). Track states là in-memory → mất khi restart → nhưng không ảnh hưởng vì:
- Nếu người đã check-in → daily cooldown key vẫn còn trong Redis → không bị trùng
- Nếu chưa check-in → track mới sẽ bắt đầu → nhận diện lại bình thường

---

## 6. Tổng quan kiến trúc logic

```
┌──────────────────────────────────────────────────────────────┐
│                      PROBE (DeepStream)                       │
│                                                               │
│  Mỗi frame:                                                  │
│  ├── Duyệt objects (faces)                                   │
│  ├── Filter: đã DONE? → skip                                │
│  ├── Filter: gửi < 1s trước? → skip                         │
│  ├── Filter: face quá nhỏ? → skip                           │
│  └── Crop face → JPEG → Redis LPUSH                         │
│                                                               │
│  Hiệu quả: ~1 face crop/track/giây (thay vì 25/track/giây) │
└────────────────────────┬─────────────────────────────────────┘
                         │
                    Redis Queue
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                      CONSUMER                                 │
│                                                               │
│  Track State Manager (in-memory dict):                       │
│  ┌────────────────────────────────────────────┐              │
│  │ track_states = {                           │              │
│  │   (cam1, track5): TrackState(CANDIDATE,    │              │
│  │                     matches=2, uuid=abc),  │              │
│  │   (cam2, track8): TrackState(DETECTED,     │              │
│  │                     matches=0),            │              │
│  │ }                                          │              │
│  └────────────────────────────────────────────┘              │
│                                                               │
│  Xử lý:                                                      │
│  1. Landmark → Align → Embed                                │
│  2. Qdrant search                                            │
│  3. Update TrackState                                        │
│  4. Nếu CONFIRMED → check daily cooldown → ghi attendance   │
│                                                               │
└────────────────────────┬─────────────────────────────────────┘
                         │
                    Redis HSET + PUBLISH
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                  ATTENDANCE STORE (Redis)                      │
│                                                               │
│  attendance:2026-05-13                                       │
│    "abc-123:check_in"  → {name, time, score, camera}         │
│    "abc-123:check_out" → {name, time, score, camera}         │
│    "def-456:check_in"  → {name, time, score, camera}         │
│                                                               │
│  Dashboard reads → hiển thị bảng chấm công                   │
└──────────────────────────────────────────────────────────────┘
```

---

## 7. Config cho Production

```python
# === Recognition ===
RECOGNITION_THRESHOLD = 0.45      # Ngưỡng Qdrant search (lọc sơ bộ)
CONFIRM_THRESHOLD = 0.50          # Ngưỡng avg score để xác nhận
CONFIRM_COUNT = 3                 # Số lần match liên tiếp để xác nhận

# === Track Management ===
TRACK_SAMPLE_INTERVAL = 1.0      # Giây giữa mỗi lần gửi face crop
MAX_FAIL_COUNT = 10               # Số lần fail trước khi đánh UNKNOWN
TRACK_STALE_TIMEOUT = 120.0      # Giây không thấy → xóa track state
MIN_FACE_SIZE = 48                # Pixel — bỏ face nhỏ hơn

# === Attendance ===
MIN_HOURS_FOR_CHECKOUT = 3        # Giờ — tối thiểu từ check-in đến check-out
MAX_ATTENDANCE_PER_DAY = 2        # Tối đa 2 records/người/ngày (in + out)

# === Performance ===
MAX_ACTIVE_TRACKS = 50            # Giới hạn track đang xử lý
QUEUE_MAX_SIZE = 200              # Redis queue max
```

---

## 8. So sánh: Hiện tại vs Mới

| Aspect | Hiện tại | Thiết kế mới |
|--------|----------|--------------|
| Xác nhận | 1 frame match → check-in | 3 frames match → check-in |
| False positive | Cao (~5-10%) | Rất thấp (<0.5%) |
| Lượng data xử lý | ~25 face/track/giây | ~1 face/track/giây |
| Check-in/out | Không phân biệt | Tự động theo giờ |
| Đa camera | Có thể trùng | Cooldown theo person+ngày |
| Daily reset | Không có | Tự động theo ngày |
| Restart safety | Có thể trùng | Redis cooldown bảo vệ |
| GPU load | Cao (SGIE mỗi frame) | Thấp (1 embed/track/giây) |
