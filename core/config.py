# -*- coding: utf-8 -*-
from typing import List, Union, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from core.validators import StrToIntList, EmptyStrToNone
from core.constants import DEFAULT_REQUEST_HEADERS

class AIDefaults(BaseSettings):
    return_face_data: bool = False # Có trả về ảnh khuôn mặt đã crop dạng base64 không
    return_landmarks: bool = False # Có trả về 5 điểm landmark khuôn mặt không
    extract_embedding: bool = True  # Có tính toán embedding khuôn mặt không
    extract_ga: bool = False # Có tính toán giới tính/tuổi không
    detect_masks: bool = False # Có bật phát hiện khẩu trang không
    det_thresh: float = 0.6 # Ngưỡng confidence cho detector
    img_req_headers: dict = DEFAULT_REQUEST_HEADERS #HTTP headers mặc định khi tải ảnh từ URL
    sslv3_hack: bool = False # 	Cho phép bypass SSL nếu server ảnh không hợp lệ

    model_config = SettingsConfigDict(env_prefix="DEF_")


class AIModels(BaseSettings):
    inference_backend: str = "onnx"# Loại backend (onnx / triton / tensorrt)
    det_name: str = "yolov5l-face" # Tên model detect khuôn mặt (mặc định yolov5l-face)
    rec_name: str = "w600k_r50" # Tên model nhận dạng (mặc định w600k_r50)
    max_size: Union[StrToIntList, List[int]] = [640, 640] # Giới hạn kích thước input image
    ga_name: Union[EmptyStrToNone, None, str] = None # Model gender/age nếu có
    mask_detector: Union[EmptyStrToNone, None, str] = None  # Model phát hiện khẩu trang nếu có
    rec_batch_size: int = 1  # Batch size khi tính embedding
    det_batch_size: int = 1 #  Batch size khi detect
    force_fp16: bool = False # Bắt buộc sử dụng half precision
    triton_uri: Optional[str] = None # URL tới Triton server nếu chạy remote inference

    model_config = SettingsConfigDict(env_prefix="AI_MODELS_")

class AzureSTTSettings(BaseSettings):
    ENDPOINT: str
    API_KEY: str
    DEPLOYMENT: str
    API_VERSION: str = "2025-03-01-preview"

    model_config = SettingsConfigDict(env_prefix="AZURE_STT_OPENAI_",env_file=".env")

class AzureGPT4OSettings(BaseSettings):
    ENDPOINT: str
    API_KEY: str
    DEPLOYMENT: str
    API_VERSION: str = "2024-12-01-preview"

    model_config = SettingsConfigDict(env_prefix="AZURE_OPENAI_",env_file=".env")

class Settings(BaseSettings):
    # Core settings
    REDIS_URL: str
    QDRANT_URL: str
    QDRANT_COLLECTION: str = "delegates"

    # Redis Stream Names
    ATTENDANCE_STREAM: str = "attendance:events"
    REGISTRATION_STREAM: str = "registration:tasks"

    # MinIO (Dùng để tải ảnh khi có yêu cầu đăng ký mới từ BE)
    MINIO_ENDPOINT: str
    MINIO_ACCESS_KEY: str
    MINIO_SECRET_KEY: str
    MINIO_BUCKET_NAME: str

    BACKEND_URL: str

    # AI settings
    models: AIModels = Field(default_factory=AIModels)
    defaults: AIDefaults = Field(default_factory=AIDefaults)

    # Azure STT
    AZURE_STT_OPENAI_ENDPOINT: str
    AZURE_STT_OPENAI_API_KEY: str
    AZURE_STT_OPENAI_DEPLOYMENT: str
    AZURE_STT_OPENAI_API_VERSION: str

    # Azure GPT4O
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_API_VERSION: str
    AZURE_GPT4O_DEPLOYMENT: str

    # Pydantic config
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()