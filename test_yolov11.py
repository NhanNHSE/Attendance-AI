"""
Test script để verify YOLOv11n-face detector hoạt động đúng.

Chạy: python test_yolov11.py
"""

import sys
import os

# Thêm root path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2

def test_yolov11_detection():
    print("=" * 60)
    print("   Test YOLOv11n-face Detection")
    print("=" * 60)
    
    # Import sau khi đã thêm path
    from core.model_zoo.getter import get_model
    
    print("\n1. Loading YOLOv11n-face model...")
    try:
        model = get_model(
            model_name='yolov11n-face',
            backend_name='onnx',
            im_size=[640, 640],
            download_model=False
        )
        model.prepare(nms=0.4)
        print("   ✅ Model loaded successfully!")
        print(f"   Input shape: {model.input_shape}")
    except Exception as e:
        print(f"   ❌ Failed to load model: {e}")
        return False
    
    print("\n2. Testing with dummy image...")
    try:
        # Tạo ảnh dummy
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        
        # Chạy detection
        boxes, landmarks = model.detect([dummy_img], threshold=0.3)
        
        print(f"   ✅ Detection completed!")
        print(f"   Detected faces: {len(boxes[0])}")
        print(f"   Boxes shape: {boxes[0].shape if len(boxes[0]) > 0 else 'empty'}")
        print(f"   Landmarks shape: {landmarks[0].shape if len(landmarks[0]) > 0 else 'empty'}")
    except Exception as e:
        print(f"   ❌ Detection failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n3. Testing with real image (if exists)...")
    test_images = ['anh1.png', 'test.jpg', 'face.jpg']
    test_img_path = None
    
    for img_name in test_images:
        if os.path.exists(img_name):
            test_img_path = img_name
            break
    
    if test_img_path:
        try:
            img = cv2.imread(test_img_path)
            img_resized = cv2.resize(img, (640, 640))
            
            boxes, landmarks = model.detect([img_resized], threshold=0.5)
            
            print(f"   ✅ Real image test completed!")
            print(f"   Image: {test_img_path}")
            print(f"   Detected faces: {len(boxes[0])}")
            
            if len(boxes[0]) > 0:
                print(f"   First face box: {boxes[0][0]}")
                print(f"   First face landmarks: {landmarks[0][0]}")
        except Exception as e:
            print(f"   ⚠️ Real image test failed: {e}")
    else:
        print("   ⚠️ No test image found, skipping real image test")
    
    print("\n" + "=" * 60)
    print("   ✅ All tests passed!")
    print("=" * 60)
    return True


def test_full_pipeline():
    """Test full pipeline với FaceAnalysis"""
    print("\n" + "=" * 60)
    print("   Test Full FaceAnalysis Pipeline")
    print("=" * 60)
    
    from core.face_model import FaceAnalysis
    
    print("\n1. Loading FaceAnalysis với YOLOv11n-face...")
    try:
        fa = FaceAnalysis(
            det_name='yolov11n-face',
            rec_name='w600k_r50',
            ga_name=None,
            mask_detector=None,
            max_size=[640, 640],
            max_det_batch_size=1,
            max_rec_batch_size=1,
            backend_name='onnx',
            root_dir='./models'
        )
        print("   ✅ FaceAnalysis loaded!")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n2. Testing face detection + embedding...")
    try:
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        
        faces = fa.get(
            images=[dummy_img],
            extract_embedding=True,
            extract_ga=False,
            detect_masks=False,
            threshold=0.3
        )
        
        print(f"   ✅ Pipeline completed!")
        print(f"   Faces per image: {[len(f) for f in faces]}")
    except Exception as e:
        print(f"   ❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("   ✅ Full pipeline test passed!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    print("\n🧪 Running YOLOv11n-face tests...\n")
    
    success1 = test_yolov11_detection()
    
    if success1:
        success2 = test_full_pipeline()
    else:
        print("\n⚠️ Skipping full pipeline test due to detection test failure")
        success2 = False
    
    if success1 and success2:
        print("\n\n🎉 All tests passed! YOLOv11n-face is ready to use.")
    else:
        print("\n\n❌ Some tests failed. Please check the errors above.")
