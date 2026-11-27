# 🧑‍💼 Attendance-AI: Edge Face-Recognition Engine

The AI service of a camera-based attendance system. It runs on an NVIDIA Jetson next to the cameras, recognizes people in live RTSP streams, and reports attendance events to the main backend in real time.

![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103-009688?logo=fastapi&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-GPU-005CED?logo=onnx&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-vector_search-DC244C)
![Redis](https://img.shields.io/badge/Redis-Streams-DC382D?logo=redis&logoColor=white)
![Jetson](https://img.shields.io/badge/NVIDIA-Jetson-76B900?logo=nvidia&logoColor=white)

## How it works

```mermaid
flowchart LR
    CAM[RTSP cameras] --> CM[Camera manager<br/>one worker per camera]
    CM --> DET[YOLOv5-Face<br/>detection]
    DET --> REC[ArcFace w600k_r50<br/>embedding]
    REC --> Q[(Qdrant<br/>face vectors)]
    Q -->|match| PUB[Publisher]
    PUB -->|attendance:events| R[(Redis Streams)]
    R --> BE[Main backend]
    BE -->|registration:tasks| R
    R --> REG[Registration worker]
    MINIO[(MinIO<br/>face photos)] --> REG
    REG -->|upsert / delete| Q
```

1. **Startup:** loads the face models, asks the backend which cameras are active and opens one stream worker per camera.
2. **Recognition:** each frame goes through face detection and embedding; the embedding is searched in Qdrant and a match is published to the `attendance:events` stream.
3. **Registration:** when HR adds or removes a person, the backend pushes a task to `registration:tasks`; the worker downloads the photo from MinIO and updates the vector in Qdrant.
4. **Photo check and control:** one worker checks that a newly uploaded registration photo contains exactly one face and replies over Redis pub/sub; another starts and stops camera workers on command from the backend.
5. **Live view:** `GET /stream/video_feed/{camera_id}` streams the annotated video (MJPEG) for the dashboard.

There is also an optional meeting audio recorder that cuts microphone audio into WAV chunks, uploads them to MinIO and queues them on `speech:tasks` for transcription.

## Features

- Multi-camera RTSP ingestion, one async worker per camera
- Face detection (YOLOv5-Face) and recognition (ArcFace `w600k_r50`) on ONNX Runtime with CUDA
- Vector search in Qdrant (match score threshold 0.5)
- Event-driven integration with the backend through Redis Streams consumer groups
- Hot registration and removal of people without restarting the service
- Graceful shutdown: workers cancelled, cameras and connections closed cleanly

## Tech stack

| Area | Tools |
|---|---|
| API | FastAPI, Uvicorn |
| Inference | ONNX Runtime GPU 1.15 (aarch64), InsightFace models, OpenCV |
| Storage | Qdrant (face vectors), MinIO (photos, audio) |
| Messaging | Redis Streams |
| Deployment | Docker Compose on NVIDIA Jetson (L4T, CUDA 11) |

## Getting started

**Requirements:** an NVIDIA Jetson with JetPack, Docker and the NVIDIA container runtime; a Redis server, a MinIO bucket and the backend service reachable from the device.

1. Create a `.env` file in the project root:

   ```env
   REDIS_URL=redis://<host>:6379/0
   QDRANT_URL=http://qdrant:6333
   QDRANT_API_KEY=<key>
   QDRANT_COLLECTION=face

   MINIO_ENDPOINT=<host>:9000
   MINIO_ACCESS_KEY=<key>
   MINIO_SECRET_KEY=<secret>
   MINIO_BUCKET_NAME=<bucket>
   MINIO_SECURE=false

   BACKEND_URL=http://<backend-host>:8000

   # Optional model settings
   AI_MODELS_DET_NAME=yolov5l-face
   AI_MODELS_REC_NAME=w600k_r50
   ```

2. Place the ONNX Runtime GPU wheel for Jetson (`onnxruntime_gpu-1.15.1-cp38-cp38-linux_aarch64.whl`) in the build context, then build and start:

   ```bash
   docker compose up -d --build
   docker compose logs -f ai_engine
   ```

3. The API listens on port `8001`. Open `http://<jetson-ip>:8001/stream/video_feed/<camera_id>` to watch a camera with recognition overlays.

## Project structure

```
api/v1/        HTTP routes (video feed)
core/          settings, model loading, face pipeline
core/model_zoo detectors, recognition backends, model registry (models/models.json)
services/      camera manager, stream, registration, verification, control and audio workers
schemas/       request and response models
main.py        FastAPI app and worker lifecycle
```

## Credits

- Face models from [InsightFace](https://github.com/deepinsight/insightface) (ArcFace) and YOLOv5-Face.
- The model zoo and inference backends are adapted from [InsightFace-REST](https://github.com/SthPhoenix/InsightFace-REST).
