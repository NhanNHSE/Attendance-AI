import cv2

STREAM_URL = "http://localhost:8000/api/v1/stream/monitor/18/1"
# STREAM_URL=0

def main():
    print(f"Đang kết nối tới stream: {STREAM_URL} ...")
    
    cap = cv2.VideoCapture(STREAM_URL)

    if not cap.isOpened():
        print("Không thể mở luồng video. Kiểm tra lại Backend hoặc URL.")
        return

    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Mất kết nối stream.")
            break

        cv2.imshow('Live Monitor from Backend', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
