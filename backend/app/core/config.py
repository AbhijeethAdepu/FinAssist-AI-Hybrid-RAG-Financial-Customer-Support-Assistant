
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "FinAssist AI"
    app_env: str = "development"
    debug: bool = True

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"

    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "finassist_knowledge_base"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    dense_top_k: int = 10
    sparse_top_k: int = 10
    rerank_top_k: int = 5

    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
