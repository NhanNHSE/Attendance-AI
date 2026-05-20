#!/usr/bin/env python3
"""
Face Registration Script (Average Embedding)
==============================================
Register faces into Qdrant using averaged embeddings.

Structure:
  test_faces/
    nguyen_van_a/       ← 1 folder = 1 person
      front.jpg
      left.jpg
      right.jpg
    tran_van_b/
      photo1.jpg
      photo2.jpg

Each person's images are averaged into 1 embedding vector.

Usage (inside ai-consumer container):
  # Register 1 person (folder of images)
  python3 /app/src/scripts/register_face.py --person /app/test_faces/nguyen_van_a

  # Register all people (scan subfolders)
  python3 /app/src/scripts/register_face.py --all /app/test_faces

  # Register a single image (fallback)
  python3 /app/src/scripts/register_face.py --image /app/test_faces/person.jpg --name "Name"

  # List all registered faces
  python3 /app/src/scripts/register_face.py --list

  # Delete a face by ID
  python3 /app/src/scripts/register_face.py --delete <uuid>
"""

import os
import sys
import uuid
import argparse
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from numpy.linalg import norm
from qdrant_client import QdrantClient, models

# ============================================
# Configuration
# ============================================
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)
COLLECTION_NAME = "face-2"
EMBEDDING_DIM = 512
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=20.0)


def ensure_collection(client):
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in collections:
        info = client.get_collection(COLLECTION_NAME)
        print(f"  Collection '{COLLECTION_NAME}' exists: {info.points_count} points")
        return
    print(f"  Creating collection '{COLLECTION_NAME}' (dim={EMBEDDING_DIM}, Cosine)...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=EMBEDDING_DIM, distance=models.Distance.COSINE)
    )
    print(f"  ✅ Collection created!")


def load_model():
    backend = os.getenv("INFERENCE_BACKEND", "onnx")
    print(f"  Loading w600k_r50 (backend={backend})...")

    if backend == "trt":
        from src.core.model_zoo.exec_backends.tensorrt_backend import Arcface
        model = Arcface(rec_name="./models/trt-engines/w600k_r50/w600k_r50.engine")
    else:
        from src.core.model_zoo.exec_backends.onnxrt_backend import Arcface
        model = Arcface(rec_name="./models/onnx/w600k_r50/w600k_r50.onnx")

    model.prepare()
    print(f"  ✅ Model loaded ({backend})")
    return model


def extract_embedding(model, image_path):
    """
    Extract L2-normalized embedding from a single image.
    IMPORTANT: Detects face first, then crops only the face region.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"    ❌ Cannot read: {image_path}")
        return None

    h, w = img.shape[:2]

    # --- Step 1: Detect face ---
    # Use OpenCV Haar cascade (built-in, no extra deps)
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    if len(faces) == 0:
        # Fallback: assume the image IS already a face crop
        print(f"    ⚠️  No face detected, using full image as crop: {os.path.basename(image_path)}")
        face_img = cv2.resize(img, (112, 112))
    else:
        # Use the largest face
        if len(faces) > 1:
            # Pick largest by area
            areas = [fw * fh for (_, _, fw, fh) in faces]
            idx = np.argmax(areas)
            fx, fy, fw, fh = faces[idx]
            print(f"    ⚠️  {len(faces)} faces found, using largest")
        else:
            fx, fy, fw, fh = faces[0]

        # Add 10% padding (same as DeepStream extract_face_crop)
        pad_w = int(fw * 0.1)
        pad_h = int(fh * 0.1)
        x1 = max(0, fx - pad_w)
        y1 = max(0, fy - pad_h)
        x2 = min(w, fx + fw + pad_w)
        y2 = min(h, fy + fh + pad_h)

        face_crop = img[y1:y2, x1:x2]
        face_img = cv2.resize(face_crop, (112, 112))
        print(f"    ✅ Face detected: ({x1},{y1})-({x2},{y2}) → 112×112")

    # --- Step 2: Get embedding ---
    embedding = model.get_embedding([face_img])

    if embedding is None or len(embedding) == 0:
        print(f"    ❌ No embedding: {image_path}")
        return None

    return embedding[0]


def get_image_files(folder):
    """Get sorted image files from a folder."""
    return sorted([
        f for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    ])


# ============================================
# Registration Functions
# ============================================
def register_person(client, model, folder_path, name=None):
    """
    Register 1 person from a folder of images.
    All image embeddings are AVERAGED into 1 representative vector.
    """
    if name is None:
        name = os.path.basename(folder_path.rstrip("/\\"))

    files = get_image_files(folder_path)
    if not files:
        print(f"  ❌ No images in {folder_path}")
        return None

    print(f"\n  👤 {name}: {len(files)} images")

    # Collect all valid embeddings
    embeddings = []
    valid_files = []
    for f in files:
        path = os.path.join(folder_path, f)
        emb = extract_embedding(model, path)
        if emb is not None:
            # L2 normalize each embedding before averaging
            emb = emb / norm(emb)
            embeddings.append(emb)
            valid_files.append(f)

    if not embeddings:
        print(f"  ❌ No valid embeddings for {name}")
        return None

    # Average all embeddings → 1 representative vector
    avg_embedding = np.mean(embeddings, axis=0)
    # L2 normalize the averaged vector
    avg_embedding = avg_embedding / norm(avg_embedding)

    print(f"  📊 Averaged {len(embeddings)} embeddings → 1 vector")

    # Store as single point in Qdrant
    point_id = str(uuid.uuid4())
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=point_id,
                vector=avg_embedding.tolist(),
                payload={
                    "name": name,
                    "num_images": len(embeddings),
                    "images": valid_files,
                    "registered_at": datetime.now().isoformat()
                }
            )
        ]
    )
    print(f"  ✅ {name} → {point_id[:8]}... ({len(embeddings)} images averaged)")
    return point_id


def register_all(client, model, root_folder):
    """Register all people from subfolders."""
    subdirs = sorted([
        d for d in os.listdir(root_folder)
        if os.path.isdir(os.path.join(root_folder, d)) and not d.startswith('.')
    ])

    if not subdirs:
        print(f"  ❌ No subfolders found in {root_folder}")
        print(f"  Expected structure: {root_folder}/<person_name>/<images>")
        return

    print(f"  Found {len(subdirs)} people: {', '.join(subdirs)}")

    results = []
    for d in subdirs:
        path = os.path.join(root_folder, d)
        pid = register_person(client, model, path)
        if pid:
            results.append((d, pid))

    print(f"\n{'='*60}")
    print(f"  Registered {len(results)}/{len(subdirs)} people")
    for name, pid in results:
        print(f"    ✅ {name} → {pid}")


def register_single_image(client, model, image_path, name="Unknown"):
    """Register a single image (fallback mode)."""
    emb = extract_embedding(model, image_path)
    if emb is None:
        return None

    # L2 normalize
    emb = emb / norm(emb)

    point_id = str(uuid.uuid4())
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=point_id,
                vector=emb.tolist(),
                payload={
                    "name": name,
                    "num_images": 1,
                    "images": [os.path.basename(image_path)],
                    "registered_at": datetime.now().isoformat()
                }
            )
        ]
    )
    print(f"  ✅ Registered: {name} → ID: {point_id}")
    return point_id


def list_faces(client):
    """List all registered faces."""
    try:
        result = client.scroll(
            collection_name=COLLECTION_NAME, limit=100,
            with_payload=True, with_vectors=False
        )
        points = result[0]

        if not points:
            print("  No faces registered.")
            return

        print(f"\n  {'ID':<38} {'Name':<18} {'Images':<8} {'Registered At'}")
        print(f"  {'-'*38} {'-'*18} {'-'*8} {'-'*20}")

        for p in points:
            pid = str(p.id)[:36]
            name = p.payload.get('name', '?')
            num = p.payload.get('num_images', '?')
            reg = p.payload.get('registered_at', '?')[:19]
            print(f"  {pid:<38} {name:<18} {num:<8} {reg}")

        print(f"\n  Total: {len(points)} people")

    except Exception as e:
        print(f"  ❌ Error: {e}")


def delete_face(client, point_id):
    """Delete a face by ID."""
    try:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(points=[point_id])
        )
        print(f"  ✅ Deleted: {point_id}")
    except Exception as e:
        print(f"  ❌ Delete failed: {e}")


def check_embeddings(model, folder_path):
    """
    Check pairwise cosine similarity between images in a folder.
    Helps verify if averaging makes sense.
    """
    name = os.path.basename(folder_path.rstrip("/\\"))
    files = get_image_files(folder_path)

    if len(files) < 2:
        print(f"  Need at least 2 images to check. Found {len(files)}.")
        return

    print(f"\n  👤 {name}: checking {len(files)} images...")

    # Extract all embeddings
    embeddings = {}
    for f in files:
        path = os.path.join(folder_path, f)
        emb = extract_embedding(model, path)
        if emb is not None:
            emb = emb / norm(emb)  # L2 normalize
            embeddings[f] = emb

    if len(embeddings) < 2:
        print("  ❌ Not enough valid embeddings.")
        return

    # Pairwise cosine similarity
    names = list(embeddings.keys())
    print(f"\n  Pairwise Cosine Similarity:")
    print(f"  {'':>30}", end="")
    for n in names:
        print(f"  {n[:12]:>12}", end="")
    print()

    all_scores = []
    for i, n1 in enumerate(names):
        print(f"  {n1[:30]:>30}", end="")
        for j, n2 in enumerate(names):
            score = float(np.dot(embeddings[n1], embeddings[n2]))
            if i != j:
                all_scores.append(score)
            mark = "  ---" if i == j else f"{score:6.3f}"
            print(f"  {mark:>12}", end="")
        print()

    # Summary
    avg = np.mean(all_scores)
    min_s = np.min(all_scores)
    max_s = np.max(all_scores)

    print(f"\n  📊 Summary:")
    print(f"     Average similarity: {avg:.3f}")
    print(f"     Min: {min_s:.3f} | Max: {max_s:.3f}")

    if avg >= 0.6:
        print(f"  ✅ Good — averaging will work well")
    elif avg >= 0.4:
        print(f"  ⚠️  Moderate — consider better photos or more images")
    else:
        print(f"  ❌ Low — images too different, averaging may not work")


def check_all_embeddings(model, root_folder):
    """Check embeddings for all people subfolders."""
    subdirs = sorted([
        d for d in os.listdir(root_folder)
        if os.path.isdir(os.path.join(root_folder, d)) and not d.startswith('.')
    ])
    for d in subdirs:
        check_embeddings(model, os.path.join(root_folder, d))


# ============================================
# Main
# ============================================
def main():
    parser = argparse.ArgumentParser(
        description="Register faces into Qdrant (average embedding)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Register 1 person (folder name = person name)
  python3 register_face.py --person /app/test_faces/nguyen_van_a

  # Register all subfolders
  python3 register_face.py --all /app/test_faces

  # Single image
  python3 register_face.py --image photo.jpg --name "Name"
        """
    )
    parser.add_argument("--person", "-p", help="Path to a person's image folder")
    parser.add_argument("--all", "-a", help="Path to root folder (scan subfolders)")
    parser.add_argument("--image", "-i", help="Path to a single face image")
    parser.add_argument("--name", "-n", default=None, help="Person name (default: folder name)")
    parser.add_argument("--list", "-l", action="store_true", help="List registered faces")
    parser.add_argument("--delete", "-d", help="Delete by UUID")
    parser.add_argument("--check", "-c", help="Check embedding similarity (folder or root)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Face Registration Tool (Average Embedding)")
    print(f"  Qdrant: {QDRANT_URL}")
    print(f"  Collection: {COLLECTION_NAME}")
    print("=" * 60)

    client = get_qdrant_client()
    ensure_collection(client)

    if args.list:
        list_faces(client)
        return

    if args.delete:
        delete_face(client, args.delete)
        return

    if args.check:
        print("\n[1] Loading recognition model...")
        model = load_model()
        path = args.check
        if os.path.isdir(os.path.join(path, os.listdir(path)[0])) if os.listdir(path) else False:
            check_all_embeddings(model, path)
        else:
            check_embeddings(model, path)
        return

    if not args.person and not args.all and not args.image:
        parser.print_help()
        return

    # Load model
    print("\n[1] Loading recognition model...")
    model = load_model()

    # Register
    if args.person:
        print(f"\n[2] Registering person from folder...")
        register_person(client, model, args.person, name=args.name)
    elif args.all:
        print(f"\n[2] Registering all people from subfolders...")
        register_all(client, model, args.all)
    elif args.image:
        name = args.name or "Unknown"
        print(f"\n[2] Registering single image...")
        register_single_image(client, model, args.image, name=name)

    # Show result
    print(f"\n[3] Registered faces:")
    list_faces(client)


if __name__ == "__main__":
    main()
