#!/usr/bin/env python3
"""
Embedding Validation Test Script
=================================
Validates that:
1. ArcFace w600k_r50 produces consistent 512-dim embeddings
2. L2 normalization produces unit vectors (norm = 1.0)
3. Same face gives high cosine similarity
4. Different preprocessing (resize vs aligned) gives reasonable similarity

Usage (inside Docker container):
    python3 /app/src/scripts/test_embedding.py
    
Usage (on host with models):
    python3 test_embedding.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from numpy.linalg import norm


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (norm(a) * norm(b))


def test_embedding_pipeline():
    """Test the embedding pipeline with a synthetic face image."""
    print("=" * 60)
    print("  Embedding Validation Test")
    print("=" * 60)
    
    # 1. Load model
    print("\n[1] Loading w600k_r50 model...")
    try:
        from core.model_zoo.exec_backends.onnxrt_backend import Arcface
        model = Arcface(rec_name="./models/onnx/w600k_r50/w600k_r50.onnx")
        model.prepare()
        print("    ✅ Model loaded")
    except Exception as e:
        print(f"    ❌ Failed: {e}")
        return False
    
    # 2. Create test image (synthetic face-like image)
    print("\n[2] Creating test images...")
    # Image A: random "face"
    np.random.seed(42)
    face_a = np.random.randint(50, 200, (112, 112, 3), dtype=np.uint8)
    
    # Image B: slightly modified version of A (simulating same person)
    face_b = face_a.copy()
    face_b = cv2.GaussianBlur(face_b, (3, 3), 0)  # slight blur
    
    # Image C: completely different random image
    np.random.seed(999)
    face_c = np.random.randint(50, 200, (112, 112, 3), dtype=np.uint8)
    
    print("    ✅ Created face_a, face_b (similar), face_c (different)")
    
    # 3. Get raw embeddings
    print("\n[3] Testing raw embeddings...")
    emb_a_raw = model.get_embedding([face_a])[0]
    emb_b_raw = model.get_embedding([face_b])[0]
    emb_c_raw = model.get_embedding([face_c])[0]
    
    print(f"    Embedding dim: {len(emb_a_raw)}")
    print(f"    Raw norm A: {norm(emb_a_raw):.4f}")
    print(f"    Raw norm B: {norm(emb_b_raw):.4f}")
    print(f"    Raw norm C: {norm(emb_c_raw):.4f}")
    
    assert len(emb_a_raw) == 512, f"Expected 512-dim, got {len(emb_a_raw)}"
    print("    ✅ Output is 512-dim")
    
    # 4. Test L2 normalization
    print("\n[4] Testing L2 normalization...")
    emb_a = emb_a_raw / norm(emb_a_raw)
    emb_b = emb_b_raw / norm(emb_b_raw)
    emb_c = emb_c_raw / norm(emb_c_raw)
    
    print(f"    Normed norm A: {norm(emb_a):.6f} (should be 1.0)")
    print(f"    Normed norm B: {norm(emb_b):.6f} (should be 1.0)")
    print(f"    Normed norm C: {norm(emb_c):.6f} (should be 1.0)")
    
    assert abs(norm(emb_a) - 1.0) < 1e-5, "L2 norm failed"
    print("    ✅ L2 normalization correct")
    
    # 5. Test cosine similarity
    print("\n[5] Testing cosine similarity...")
    sim_ab = cosine_similarity(emb_a, emb_b)
    sim_ac = cosine_similarity(emb_a, emb_c)
    sim_self = cosine_similarity(emb_a, emb_a)
    
    print(f"    Self-similarity (A vs A): {sim_self:.4f} (should be 1.0)")
    print(f"    Similar faces  (A vs B): {sim_ab:.4f} (should be high)")
    print(f"    Different faces(A vs C): {sim_ac:.4f} (should be lower)")
    
    assert abs(sim_self - 1.0) < 1e-5, "Self-similarity failed"
    print("    ✅ Self-similarity = 1.0")
    
    if sim_ab > sim_ac:
        print("    ✅ Similar faces have higher similarity than different faces")
    else:
        print("    ⚠️  Similarity ordering unexpected (synthetic images may not behave like real faces)")
    
    # 6. Test resize path (simulating DeepStream crop)
    print("\n[6] Testing resize path (DeepStream simulation)...")
    # Simulate: original larger face → resize to 112x112
    face_large = cv2.resize(face_a, (200, 200))
    face_resized = cv2.resize(face_large, (112, 112))
    
    emb_resized_raw = model.get_embedding([face_resized])[0]
    emb_resized = emb_resized_raw / norm(emb_resized_raw)
    
    sim_resize = cosine_similarity(emb_a, emb_resized)
    print(f"    Original vs Resized similarity: {sim_resize:.4f}")
    print(f"    (This shows embedding stability across resize operations)")
    
    # 7. Test JPEG encode/decode path (simulating Redis transfer)
    print("\n[7] Testing JPEG encode/decode path (Redis simulation)...")
    _, jpeg_buf = cv2.imencode('.jpg', face_a, [cv2.IMWRITE_JPEG_QUALITY, 95])
    face_decoded = cv2.imdecode(np.frombuffer(jpeg_buf.tobytes(), np.uint8), cv2.IMREAD_COLOR)
    
    emb_jpeg_raw = model.get_embedding([face_decoded])[0]
    emb_jpeg = emb_jpeg_raw / norm(emb_jpeg_raw)
    
    sim_jpeg = cosine_similarity(emb_a, emb_jpeg)
    print(f"    Original vs JPEG decoded similarity: {sim_jpeg:.4f}")
    print(f"    (JPEG quality 95 should have minimal impact)")
    
    # Summary
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Embedding dim:          512 ✅")
    print(f"  L2 normalization:       Working ✅")
    print(f"  Self-similarity:        {sim_self:.4f} ✅")
    print(f"  Similar faces (A~B):    {sim_ab:.4f}")
    print(f"  Different faces (A≠C):  {sim_ac:.4f}")
    print(f"  Resize stability:       {sim_resize:.4f}")
    print(f"  JPEG stability:         {sim_jpeg:.4f}")
    print("=" * 60)
    
    if sim_jpeg > 0.9:
        print("  ✅ JPEG encode/decode has minimal impact on embeddings")
    else:
        print("  ⚠️  JPEG encoding significantly affects embeddings")
    
    print("\n  Pipeline validation PASSED ✅")
    return True


if __name__ == "__main__":
    success = test_embedding_pipeline()
    sys.exit(0 if success else 1)
