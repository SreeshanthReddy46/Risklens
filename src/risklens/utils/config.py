from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

class Settings(BaseSettings):
    """Environment-backend runtime settings for RiskLens."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    risklens_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    database_url: str = Field(default="postgresql+psycopg://risklens:risklens_secret@localhost:5432/risklens")
    redis_url: str = Field(default="redis://localhost:6379/0")
    mlflow_tracking_url: str = Field(default="http://localhost:5000")
    mlflow_experiment_name: str = Field(default="risklens-fraud-detection")

    llm_provider: str = Field(default="template")
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.2:3b")
    anthropic_spi_key: str = Field(default="")
    anthropic_model: str = Field(default="claude-3-5-haiku-latest")

    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    model_stage: str = Field(default="Production")
    entity_hash_salt: str = Field(default="risklens-upi-v1-salt")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

def load_yaml(relative_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file related to the repository root or absolute path."""
    path = Path(relative_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found:          ")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}

def save_yaml(data: dict[str, Any], relative_path: str | Path) -> Path:
    """Persist dictionary data to YAML file."""
    path = Path(relative_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return path

def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a path against PROJECT_ROOT."""
    path = Path(relative_path)
    return path if path.is_absolute() else PROJECT_ROOT / path