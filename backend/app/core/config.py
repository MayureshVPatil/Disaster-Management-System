"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    PROJECT_NAME: str = "geospatial-disaster-assessment"
    ENVIRONMENT: str = "local"
    SECRET_KEY: str = "dev-secret-change-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 720
    AUTH_REQUIRED: bool = False

    DATABASE_URL: str = f"sqlite:///{(PROJECT_ROOT / 'storage' / 'bda_local.db').as_posix()}"
    WORKER_MODE: str = "local"  # "local" or "celery"
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"

    STORAGE_ROOT: str = str(PROJECT_ROOT / "storage")
    MAX_UPLOAD_MB: int = 512

    ML_CONFIG_PATH: str = str(PROJECT_ROOT / "ml" / "configs" / "default.yaml")
    SEG_CHECKPOINT_PATH: str = str(PROJECT_ROOT / "ml" / "checkpoints" / "seg_baseline.pt")
    DAMAGE_CHECKPOINT_PATH: str = str(PROJECT_ROOT / "ml" / "checkpoints" / "damage_baseline.pt")

    DEFAULT_CRS: str = "EPSG:4326"
    TILE_SIZE: int = 512
    TILE_OVERLAP: int = 64
    REVIEW_THRESHOLD: float = 0.55
    MODEL_VERSION: str = "building-damage-v0.1"

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    Path(settings.STORAGE_ROOT).mkdir(parents=True, exist_ok=True)
    return settings
