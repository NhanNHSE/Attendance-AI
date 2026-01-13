#!/usr/bin/env python3
"""
DeepStream Test Script (Windows Compatible)
============================================
Mô phỏng DeepStream bằng OpenCV để test trên Windows.
Đọc từ webcam hoặc video file, push vào Redis queue.

Cách chạy:
    # Test với webcam
    python test_stream.py --webcam

    # Test với video file  
    python test_stream.py --video path/to/video.mp4

    # Test với RTSP camera (nếu có)
    python test_stream.py --rtsp rtsp://user:pass@ip:554/stream
"""

import argparse
import base64
import json
import time
import sys
import cv2
import redis
import numpy as np
from datetime import datetime

# Config
REDIS_HOST = "localhost"  # Đổi thành "redis" nếu chạy trong Docker
REDIS_PORT = 6379
REDIS_QUEUE_KEY = "icare:frames"
FRAME_INTERVAL = 5
JPEG_QUALITY = 85


def connect_redis():
    """Kết nối Redis"""
    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0)
        r.ping()
        print(f"✅ Connected to Redis at {REDIS_HOST}:{REDIS_PORT}")
        return r
    except Exception as e:
        print(f"❌ Cannot connect to Redis: {e}")
        print("\nĐảm bảo Redis đang chạy:")
        print("  docker run -d -p 6379:6379 --name test-redis redis:alpine")
        sys.exit(1)


def process_source(source, source_type="webcam"):
    """Xử lý video source và push to Redis"""
    
    r = connect_redis()
    
    # Open video source
    if source_type == "webcam":
        cap = cv2.VideoCapture(0)
        print("📹 Opening webcam...")
    elif source_type == "video":
        cap = cv2.VideoCapture(source)
        print(f"🎬 Opening video: {source}")
    elif source_type == "rtsp":
        cap = cv2.VideoCapture(source)
        print(f"📡 Opening RTSP: {source}")
    else:
        print(f"Unknown source type: {source_type}")
        sys.exit(1)
        
    if not cap.isOpened():
        print("❌ Cannot open video source")
        sys.exit(1)
        
    print("✅ Video source opened")
    print(f"   Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"   FPS: {cap.get(cv2.CAP_PROP_FPS)}")
    print()
    print("🎬 Streaming... Press 'q' to stop")
    print("-" * 50)
    
    frame_count = 0
    published = 0
    start_time = time.time()
    
    # Fake camera_id and meeting_id for testing
    camera_id = 1
    meeting_id = 1
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                if source_type == "video":
                    # Loop video
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print("Lost video source")
                    break
                    
            frame_count += 1
            
            # Only process every N frames
            if frame_count % FRAME_INTERVAL != 0:
                # Show frame but don't publish
                cv2.imshow("DeepStream Test", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Encode to JPEG
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            _, encoded = cv2.imencode('.jpg', frame, encode_params)
            frame_bytes = encoded.tobytes()
            
            # Create payload
            payload = {
                "camera_id": camera_id,
                "meeting_id": meeting_id,
                "timestamp": time.time(),
                "frame_b64": base64.b64encode(frame_bytes).decode('utf-8')
            }
            
            # Push to Redis
            r.lpush(REDIS_QUEUE_KEY, json.dumps(payload))
            published += 1
            
            # Get queue length
            queue_len = r.llen(REDIS_QUEUE_KEY)
            
            # Print stats
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            
            print(f"\r📊 Frames={frame_count} | Published={published} | "
                  f"Queue={queue_len} | FPS={fps:.1f}", end="", flush=True)
            
            # Draw info on frame
            info = f"Published: {published} | Queue: {queue_len}"
            cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
            cv2.putText(frame, datetime.now().strftime("%H:%M:%S"), 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("DeepStream Test", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n\nStopped by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
    print(f"\n\n📈 Summary:")
    print(f"   Total frames: {frame_count}")
    print(f"   Published: {published}")
    print(f"   Queue length: {r.llen(REDIS_QUEUE_KEY)}")


def monitor_queue():
    """Monitor Redis queue (không cần video source)"""
    r = connect_redis()
    
    print("📊 Monitoring Redis queue...")
    print("   Press Ctrl+C to stop")
    print("-" * 50)
    
    try:
        while True:
            queue_len = r.llen(REDIS_QUEUE_KEY)
            print(f"\rQueue length: {queue_len}", end="", flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n\nStopped")


def consume_test():
    """Test consume từ queue (giống như AI Worker sẽ làm)"""
    r = connect_redis()
    
    print("🧠 Test consuming from Redis queue...")
    print("   Press Ctrl+C to stop")
    print("-" * 50)
    
    consumed = 0
    
    try:
        while True:
            # BRPOP like AI Worker
            result = r.brpop(REDIS_QUEUE_KEY, timeout=1)
            
            if result is None:
                print(f"\rWaiting... (consumed={consumed})", end="", flush=True)
                continue
                
            _, data = result
            payload = json.loads(data)
            
            # Decode frame
            frame_bytes = base64.b64decode(payload["frame_b64"])
            nparr = np.frombuffer(frame_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            consumed += 1
            
            print(f"\r✅ Consumed frame #{consumed} | "
                  f"camera={payload['camera_id']} | "
                  f"meeting={payload['meeting_id']} | "
                  f"size={frame.shape}", end="", flush=True)
            
            # Show frame
            cv2.imshow("Consumed Frame", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print(f"\n\nConsumed {consumed} frames total")
    finally:
        cv2.destroyAllWindows()


def clear_queue():
    """Clear Redis queue"""
    r = connect_redis()
    
    length = r.llen(REDIS_QUEUE_KEY)
    r.delete(REDIS_QUEUE_KEY)
    print(f"🗑️ Cleared {length} messages from queue")


def main():
    parser = argparse.ArgumentParser(description="DeepStream Test Script")
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--webcam", action="store_true", help="Use webcam")
    group.add_argument("--video", type=str, help="Path to video file")
    group.add_argument("--rtsp", type=str, help="RTSP URL")
    group.add_argument("--monitor", action="store_true", help="Monitor queue only")
    group.add_argument("--consume", action="store_true", help="Test consuming from queue")
    group.add_argument("--clear", action="store_true", help="Clear the queue")
    
    parser.add_argument("--camera-id", type=int, default=1, help="Camera ID (default: 1)")
    parser.add_argument("--meeting-id", type=int, default=1, help="Meeting ID (default: 1)")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("  DeepStream Test Script (Windows Compatible)")
    print("=" * 50)
    print()
    
    if args.webcam:
        process_source(0, "webcam")
    elif args.video:
        process_source(args.video, "video")
    elif args.rtsp:
        process_source(args.rtsp, "rtsp")
    elif args.monitor:
        monitor_queue()
    elif args.consume:
        consume_test()
    elif args.clear:
        clear_queue()


if __name__ == "__main__":
    main()
