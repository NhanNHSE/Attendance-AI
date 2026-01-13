from celery import Celery
from core.config import settings

celery_app = Celery(
    "tasks",
    broker=settings.REDIS_URL,
    include=["tasks.ai_tasks"] 
)

celery_app.conf.update(
    task_track_started=True
)

# Redis sẽ được dùng làm "broker" cho Celery, 
# tức là nơi để FastAPI "gửi" task vào 
# và Celery worker "nhận" task ra để xử lý.
