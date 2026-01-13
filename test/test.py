from services.attendance_service import get_face_embedding_from_image, search_qdrant

with open(r"C:\iCare\test.jpg", "rb") as f:     # thay "test.jpg" bằng đường dẫn ảnh của bạn
    image_bytes = f.read()
import asyncio
vector = asyncio.run(get_face_embedding_from_image(image_bytes=image_bytes))
print(asyncio.run(search_qdrant(vector)))

