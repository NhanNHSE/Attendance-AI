from typing import List, Union, Optional
from pydantic import Field, field_validator, BeforeValidator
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

    model_config = SettingsConfigDict(env_prefix='DEF_')


class AIModels(BaseSettings):
    inference_backend: str = 'onnx' # Loại backend (onnx / triton / tensorrt)
    det_name: str = 'yolov11n-face' # Tên model detect khuôn mặt (YOLOv11n-face - nhẹ hơn, nhanh hơn)
    rec_name: str = 'w600k_r50' # Tên model nhận dạng (mặc định w600k_r50)
    max_size: Union[StrToIntList, List[int]] = [640, 640] # Giới hạn kích thước input image
    ga_name: Union[EmptyStrToNone, None, str] = None # Model gender/age nếu có
    mask_detector: Union[EmptyStrToNone, None, str] = None  # Model phát hiện khẩu trang nếu có
    rec_batch_size: int = 1  # Batch size khi tính embedding
    det_batch_size: int = 1 #  Batch size khi detect
    force_fp16: bool = False # Bắt buộc sử dụng half precision
    triton_uri: Optional[str] = None # URL tới Triton server nếu chạy remote inference

    model_config = SettingsConfigDict(env_prefix='AI_MODELS_')

class Settings(BaseSettings):
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    LOG_LEVEL: str = 'INFO'
    PORT: int = 8000

    DATABASE_URL: str
    SYNC_DATABASE_URL: str

    REDIS_URL: str

    QDRANT_URL: str
    QDRANT_API_KEY: str

    MINIO_ENDPOINT: str = "minio:9000"
    MINIO_ACCESS_KEY: str
    MINIO_SECRET_KEY: str
    MINIO_BUCKET_NAME: str

    DATA_ENCRYPTION_KEY: str 
    
    models: AIModels = Field(default_factory=AIModels)
    defaults: AIDefaults = Field(default_factory=AIDefaults)

    model_config = SettingsConfigDict(
        env_file='.env', 
        env_file_encoding='utf-8', 
        case_sensitive=False,
        extra='ignore'
    )

settings = Settings()