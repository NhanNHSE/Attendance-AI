import cv2
import asyncio
import numpy as np
from typing import Generator
from sqlalchemy import select
from db.session import AsyncSessionLocal
from db.models.resource_model import Camera
from util.security import decrypt_password
from services.ai_service import detect_faces_and_embed
from services.vector_service import search_qdrant
from services.attendance_service import process_silent_checkin
from db.models.delegate_model import Delegate
from logger import logger

DELEGATE_CACHE = {}

async def get_stream_generator(camera_id: int, meeting_id: int):
    rtsp_url = ""
    async with AsyncSessionLocal() as db:
        camera = await db.get(Camera, camera_id)
        if not camera:
            logger.error(f"Camera {camera_id} not found")
            return
        
        real_pass = decrypt_password(camera.encrypted_password)
        if "rtsp://" not in (camera.rtsp_url or ""):
            clean_path = (camera.rtsp_url or "").lstrip("/")
            
            rtsp_url = f"rtsp://{camera.username}:{real_pass}@{camera.ip_address}:554/{clean_path}"
        else:
            rtsp_url = camera.rtsp_url

    cap = cv2.VideoCapture(rtsp_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        logger.error(f"Cannot open RTSP stream: {rtsp_url}")
        return

    logger.info(f"Started monitoring Camera {camera_id} for Meeting {meeting_id}")

    frame_count = 0
    SKIP_FRAMES = 5
    current_faces = [] 

    while True:
        success, frame = cap.read()
        if not success:
            logger.warning("Lost connection to camera")
            break

        frame_count += 1
        
        if frame_count % (SKIP_FRAMES + 1) == 0:
            _, img_encoded = cv2.imencode('.jpg', frame)
            image_bytes = img_encoded.tobytes()
            
            faces_data = await detect_faces_and_embed(image_bytes)
            
            current_faces = [] 
            
            if faces_data:
                for face in faces_data:
                    bbox = face["bbox"]
                    embedding = face["embedding"]
                    
                    qdrant_uuid = await search_qdrant(embedding, threshold=0.6)
                    
                    name = "Unknown"
                    color = (0, 0, 255) 

                    if qdrant_uuid:
                        if qdrant_uuid in DELEGATE_CACHE:
                            name = DELEGATE_CACHE[qdrant_uuid]
                        else:
                            async with AsyncSessionLocal() as db:
                                stmt = select(Delegate).where(Delegate.qdrant_id == str(qdrant_uuid))
                                delegate = (await db.execute(stmt)).scalar_one_or_none()
                                if delegate:
                                    name = delegate.full_name
                                    DELEGATE_CACHE[qdrant_uuid] = name
                                    
                                    await process_silent_checkin(db, meeting_id, delegate.id)

                        color = (0, 255, 0) 

                    current_faces.append({
                        "bbox": bbox,
                        "name": name,
                        "color": color
                    })

        for face in current_faces:
            x1, y1, x2, y2 = face["bbox"]
            color = face["color"]
            name = face["name"]
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + 200, y1), color, -1)
            cv2.putText(frame, name, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        await asyncio.sleep(0.01)

    cap.release()