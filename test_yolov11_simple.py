"""
Simple test để verify YOLOv11n-face detector structure.
Không cần các dependencies phức tạp.
"""

import sys
import os

# Thêm root path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_model_config():
    """Test model configuration exists"""
    print("1. Testing model configuration...")
    
    import json
    with open('models/models.json', 'r') as f:
        models = json.load(f)
    
    if 'yolov11n-face' in models:
        config = models['yolov11n-face']
        print(f"   ✅ yolov11n-face found in models.json")
        print(f"   Function: {config.get('function')}")
        print(f"   Shape: {config.get('shape')}")
        print(f"   Output shape: {config.get('output_shape')}")
        return True
    else:
        print("   ❌ yolov11n-face NOT found in models.json")
        return False


def test_detector_import():
    """Test detector class can be imported"""
    print("\n2. Testing detector import...")
    
    try:
        from core.model_zoo.detectors.yolov11_face import YoloV11, generate_pseudo_landmarks
        print("   ✅ YoloV11 class imported successfully")
        print("   ✅ generate_pseudo_landmarks imported successfully")
        return True
    except Exception as e:
        print(f"   ❌ Import failed: {e}")
        return False


def test_pseudo_landmarks():
    """Test pseudo landmarks generation"""
    print("\n3. Testing pseudo landmarks generation...")
    
    try:
        import numpy as np
        from core.model_zoo.detectors.yolov11_face import generate_pseudo_landmarks
        
        # Fake bounding boxes: [x1, y1, x2, y2, conf]
        boxes = np.array([
            [100, 100, 200, 200, 0.9],
            [300, 300, 400, 400, 0.8]
        ], dtype=np.float32)
        
        landmarks = generate_pseudo_landmarks(boxes)
        
        print(f"   Input boxes shape: {boxes.shape}")
        print(f"   Output landmarks shape: {landmarks.shape}")
        print(f"   Expected shape: (2, 5, 2)")
        
        if landmarks.shape == (2, 5, 2):
            print("   ✅ Pseudo landmarks shape correct!")
            print(f"   First face landmarks:\n{landmarks[0]}")
            return True
        else:
            print("   ❌ Landmarks shape incorrect!")
            return False
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_face_detectors_import():
    """Test face_detectors module"""
    print("\n4. Testing face_detectors module...")
    
    try:
        from core.model_zoo.face_detectors import yolov5_face, yolov11_face
        print("   ✅ yolov5_face function imported")
        print("   ✅ yolov11_face function imported")
        return True
    except Exception as e:
        print(f"   ❌ Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_getter_func_map():
    """Test getter has yolov11_face in func_map"""
    print("\n5. Testing getter func_map...")
    
    try:
        from core.model_zoo.getter import func_map
        
        if 'yolov11_face' in func_map:
            print("   ✅ yolov11_face is in func_map")
            return True
        else:
            print("   ❌ yolov11_face NOT in func_map")
            print(f"   Available functions: {list(func_map.keys())}")
            return False
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_onnx_model_exists():
    """Test ONNX model file exists"""
    print("\n6. Testing ONNX model files...")
    
    det_path = 'models/onnx/yolov11n-face/yolov11n-face.onnx'
    rec_path = 'models/onnx/w600k_r50/w600k_r50.onnx'
    
    det_exists = os.path.exists(det_path)
    rec_exists = os.path.exists(rec_path)
    
    print(f"   Detection model ({det_path}): {'✅ EXISTS' if det_exists else '❌ NOT FOUND'}")
    print(f"   Recognition model ({rec_path}): {'✅ EXISTS' if rec_exists else '❌ NOT FOUND'}")
    
    return det_exists and rec_exists


def test_trt_model_exists():
    """Test TensorRT engine files exist"""
    print("\n7. Testing TensorRT engine files...")
    
    det_path = 'models/trt-engines/yolov11n-face/yolov11n-face.engine'
    rec_path = 'models/trt-engines/w600k_r50/w600k_r50.engine'
    
    det_exists = os.path.exists(det_path)
    rec_exists = os.path.exists(rec_path)
    
    print(f"   Detection engine ({det_path}): {'✅ EXISTS' if det_exists else '⚠️ NOT FOUND (OK for dev)'}")
    print(f"   Recognition engine ({rec_path}): {'✅ EXISTS' if rec_exists else '⚠️ NOT FOUND (OK for dev)'}")
    
    return True  # TRT engines are optional for development


if __name__ == "__main__":
    print("=" * 60)
    print("   YOLOv11n-face Integration Test (Simple)")
    print("=" * 60)
    
    results = []
    
    results.append(("Model Config", test_model_config()))
    results.append(("Detector Import", test_detector_import()))
    results.append(("Pseudo Landmarks", test_pseudo_landmarks()))
    results.append(("Face Detectors", test_face_detectors_import()))
    results.append(("Getter Func Map", test_getter_func_map()))
    results.append(("ONNX Models", test_onnx_model_exists()))
    results.append(("TRT Engines", test_trt_model_exists()))
    
    print("\n" + "=" * 60)
    print("   Summary")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   {name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("   🎉 All tests passed!")
    else:
        print("   ⚠️ Some tests failed. Check errors above.")
    print("=" * 60)
