from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="SCHEMATIC_",
        extra="ignore",
    )

    # Core Gemini configuration (supports SCHEMATIC_GEMINI_API_KEY or GEMINI_API_KEY)
    gemini_api_key: SecretStr = Field(
        ...,
        validation_alias="GEMINI_API_KEY",
        description="Google GenAI API key for schematic extraction.",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Target Gemini model ID for multimodal schematic parsing.",
    )
    request_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=300,
        description="Timeout per VLM extraction call in seconds.",
    )

    # Deterministic PDF rasterization settings
    render_dpi: int = Field(
        default=300,
        ge=72,
        le=600,
        description="Dots per inch used when rendering PDF schematic pages to PNG.",
    )
    data_raw_dir: Path = Field(default=Path("data/raw"))
    data_processed_dir: Path = Field(default=Path("data/processed"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance for production execution."""
    return Settings()
