import numpy as np
from numba import njit

@njit
def nms(dets: np.ndarray, thresh: float = 0.4):
    x1= dets[:, 0]
    y1= dets[:, 1]
    x2= dets[:, 2]
    y2= dets[:, 3]
    score = dets[:, 4]

    areas = ((x2 - x1) + 1 ) * ((y2 -y1) + 1)
    order = score.argsort()[::-1] 
    # argsort trả về chỉ số (index) sắp xếp scores tăng dần
    # [::-1] toán tử đảo ngược mảng trong Python.

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])   # ✅ min
        yy2 = np.minimum(y2[i], y2[order[1:]])   # ✅ min
                
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)

        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(iou <= thresh)[0]
        order = order[inds + 1]
    return keep

if __name__ == "__main__":
        # --- Ví dụ dữ liệu ---
    # Mỗi hàng: [x1, y1, x2, y2, score]
    dets = np.array([
        [10, 10, 50, 50, 0.95],   # Box 1
        [12, 12, 48, 48, 0.90],   # Box 2 (trùng gần box 1)
        [100, 100, 150, 150, 0.80],  # Box 3 (ở xa)
        [105, 105, 155, 155, 0.70],  # Box 4 (gần box 3)
    ])

    # --- Chạy thử ---
    keep_indices = nms(dets, thresh=0.4)
    print("Giữ lại box có chỉ số:", keep_indices)
    print("Kết quả sau NMS:")
    print(dets[keep_indices])
