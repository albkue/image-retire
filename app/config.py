"""ML Search Service Configuration."""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings for ML Search Service."""

    # Service
    SERVICE_NAME: str = "ml-search-service"
    SERVICE_PORT: int = 8001

    # Main API
    MAIN_API_URL: str = "http://localhost:8085"

    # Model paths
    YOLO_MODEL: str = "models/car_parts_v1.pt"
    UNKNOWN_PARTS_LOG_DIR: str = "data/unknown_parts"
    CLIP_MODEL: str = "openai/clip-vit-large-patch14"

    # Confidence thresholds
    YOLO_CONFIDENCE_THRESHOLD: float = 0.5
    OCR_CONFIDENCE_THRESHOLD: float = 0.6
    # Max side length for OCR input — original image is capped here before OCR
    # Keeps inference fast while preserving far more text detail than 640px
    OCR_MAX_SIZE: int = 1280

    # Fine-tuned OCR recognition model (exported inference dir).
    # Leave empty to use the stock PaddleOCR English model.
    # The char dict must match the one used during fine-tuning.
    OCR_REC_MODEL_DIR: str = ""
    OCR_REC_CHAR_DICT: str = "scripts/ocr_finetune/car_parts_dict.txt"

    # FAISS
    FAISS_INDEX_PATH: str = "./data/faiss_index"
    EMBEDDING_DIMENSION: int = 768

    # Text embedding (BGE-M3)
    TEXT_MODEL: str = "BAAI/bge-m3"
    TEXT_EMBEDDING_DIMENSION: int = 1024

    # GPU settings
    USE_GPU: bool = False

    # Feature flags (disable heavy models for low-RAM environments)
    ENABLE_OCR: bool = True
    ENABLE_TEXT_SEARCH: bool = True

    # Search thresholds (centralised so env-var overrides work across the pipeline)
    NO_MATCH_THRESHOLD: float = 0.35
    OCR_CONFIDENCE_GATE: float = 0.5
    YOLO_CONFIDENCE_GATE: float = 0.4

    # CORS
    CORS_ORIGINS: str = "*"

    # Security
    API_KEY: str = ""

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
