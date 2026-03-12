#!/usr/bin/env python3
"""
Face Registration Script
=========================
Register faces into Qdrant for recognition testing.

Steps:
  1. Ensure Qdrant 'face' collection exists (512-dim, Cosine)
  2. Load face image(s)
  3. Detect face & extract embedding via ArcFace w600k_r50
  4. L2 normalize embedding
  5. Upsert into Qdrant

Usage (inside ai-consumer container):
  # Register a single face image
  python3 /app/deepstream/register_face.py --image /app/test_faces/person1.jpg --name "Nguyen Van A"

  # Register all images in a folder
  python3 /app/deepstream/register_face.py --folder /app/test_faces/ --name "Nguyen Van A"

  # List all registered faces
  python3 /app/deepstream/register_face.py --list

  # Delete a face by ID
  python3 /app/deepstream/register_face.py --delete <uuid>
"""

import os
import sys
import uuid
import argparse
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from numpy.linalg import norm
from qdrant_client import QdrantClient, models

# ============================================
# Configuration
# ============================================
QDRANT_URL = os.getenv("QDRANT_URL", "http://192.168.1.40:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)
COLLECTION_NAME = "face-2"
EMBEDDING_DIM = 512


def get_qdrant_client():
    """Create Qdrant client (sync version for simplicity)."""
    return QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=20.0
    )


def ensure_collection(client):
    """Create 'face' collection if it doesn't exist."""
    collections = client.get_collections().collections
    names = [c.name for c in collections]

    if COLLECTION_NAME in names:
        info = client.get_collection(COLLECTION_NAME)
        print(f"  Collection '{COLLECTION_NAME}' exists: {info.points_count} points")
        return

    print(f"  Creating collection '{COLLECTION_NAME}' (dim={EMBEDDING_DIM}, Cosine)...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=EMBEDDING_DIM,
            distance=models.Distance.COSINE
        )
    )
    print(f"  ✅ Collection created!")


def load_recognition_model():
    """Load ArcFace w600k_r50 for embedding extraction."""
    print("  Loading w600k_r50 model...")
    from core.model_zoo.exec_backends.onnxrt_backend import Arcface
    model = Arcface(rec_name="./models/onnx/w600k_r50/w600k_r50.onnx")
    model.prepare()
    print("  ✅ Model loaded")
    return model


def extract_embedding(model, image_path):
    """
    Extract face embedding from image.
    Uses simple resize (same as DeepStream path) for consistency.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"  ❌ Cannot read image: {image_path}")
        return None

    h, w = img.shape[:2]
    print(f"  Image: {image_path} ({w}x{h})")

    # Resize to 112x112 (same as DeepStream extract_face_crop)
    face_img = cv2.resize(img, (112, 112))

    # Get embedding
    embedding = model.get_embedding([face_img])
    if embedding is None or len(embedding) == 0:
        print("  ❌ Failed to extract embedding")
        return None

    emb = embedding[0]

    # L2 normalize (same as redis_consumer_nvinfer.py)
    emb_norm = norm(emb)
    if emb_norm > 0:
        emb = emb / emb_norm

    print(f"  ✅ Embedding: dim={len(emb)}, norm={norm(emb):.4f}")
    return emb.tolist()


def register_face(client, model, image_path, name="Unknown"):
    """Register a single face image into Qdrant."""
    embedding = extract_embedding(model, image_path)
    if embedding is None:
        return None

    point_id = str(uuid.uuid4())

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "name": name,
                    "image": os.path.basename(image_path),
                    "registered_at": str(
                        __import__('datetime').datetime.now().isoformat()
                    )
                }
            )
        ]
    )

    print(f"  ✅ Registered: {name} -> ID: {point_id}")
    return point_id


def register_folder(client, model, folder_path, name="Unknown"):
    """Register all images in a folder."""
    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    files = sorted([
        f for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in exts
    ])

    if not files:
        print(f"  ❌ No images found in {folder_path}")
        return

    print(f"  Found {len(files)} images in {folder_path}")
    ids = []
    for f in files:
        path = os.path.join(folder_path, f)
        pid = register_face(client, model, path, name=name)
        if pid:
            ids.append(pid)

    print(f"\n  ✅ Registered {len(ids)}/{len(files)} faces for '{name}'")


def list_faces(client):
    """List all registered faces in Qdrant."""
    try:
        result = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            with_payload=True,
            with_vectors=False
        )
        points = result[0]

        if not points:
            print("  No faces registered yet.")
            return

        print(f"\n  {'ID':<40} {'Name':<20} {'Image':<25} {'Registered At'}")
        print(f"  {'-'*40} {'-'*20} {'-'*25} {'-'*25}")

        for p in points:
            pid = str(p.id)[:36]
            name = p.payload.get('name', '?')
            img = p.payload.get('image', '?')
            reg = p.payload.get('registered_at', '?')[:19]
            print(f"  {pid:<40} {name:<20} {img:<25} {reg}")

        print(f"\n  Total: {len(points)} faces")

    except Exception as e:
        print(f"  ❌ Error listing faces: {e}")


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


def main():
    parser = argparse.ArgumentParser(description="Register faces into Qdrant")
    parser.add_argument("--image", "-i", help="Path to a single face image")
    parser.add_argument("--folder", "-f", help="Path to folder of face images")
    parser.add_argument("--name", "-n", default="Unknown", help="Name of the person")
    parser.add_argument("--list", "-l", action="store_true", help="List all registered faces")
    parser.add_argument("--delete", "-d", help="Delete face by UUID")
    args = parser.parse_args()

    print("=" * 60)
    print("  Face Registration Tool")
    print(f"  Qdrant: {QDRANT_URL}")
    print(f"  Collection: {COLLECTION_NAME}")
    print("=" * 60)

    # Connect to Qdrant
    print("\n[1] Connecting to Qdrant...")
    client = get_qdrant_client()
    ensure_collection(client)

    # Handle commands
    if args.list:
        print("\n[2] Listing registered faces...")
        list_faces(client)
        return

    if args.delete:
        print(f"\n[2] Deleting face {args.delete}...")
        delete_face(client, args.delete)
        return

    if not args.image and not args.folder:
        parser.print_help()
        print("\n  ⚠️  Please specify --image or --folder")
        return

    # Load model
    print("\n[2] Loading recognition model...")
    model = load_recognition_model()

    # Register
    if args.image:
        print(f"\n[3] Registering face from image...")
        register_face(client, model, args.image, name=args.name)
    elif args.folder:
        print(f"\n[3] Registering faces from folder...")
        register_folder(client, model, args.folder, name=args.name)

    # Show current state
    print(f"\n[4] Current registered faces:")
    list_faces(client)


if __name__ == "__main__":
    main()
