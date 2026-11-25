"""Application configuration for ForgeAI."""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="FORGEAI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.2:1b")
    ollama_timeout: float = Field(default=120.0)
    ollama_temperature: float = Field(default=0.1)

    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    allow_tfidf_fallback: bool = Field(default=True)

    max_opt_iterations: int = Field(default=3, ge=1, le=3)
    target_pass_rate: float = Field(default=0.85, ge=0.0, le=1.0)
    min_eval_cases: int = Field(default=20, ge=1)

    prompts_dir: Path = Field(default=PROJECT_ROOT / "prompts")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
