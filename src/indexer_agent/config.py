"""Application configuration."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "indexer-agent"
    log_level: str = "info"

    # Embeddings
    # Provider: local (Hugging Face sentence-transformers), voyage, cohere, ollama
    embedding_provider: str = "local"
    # Hugging Face model name. Examples:
    #   CPU-friendly: sentence-transformers/all-MiniLM-L6-v2 (384d)
    #   Quality CPU/GPU: BAAI/bge-large-en-v1.5 (1024d)
    #   Multilingual: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384d)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Device for local embeddings: cpu, cuda, or cuda:0/cuda:1 for a specific GPU
    embedding_device: str = "cpu"
    embedding_dimension: int = 384
    voyage_api_key: str | None = None
    cohere_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_url: str = "http://localhost:11434"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "knowledge_chunks"

    # Kuzu
    kuzu_path: str = "./data/kuzu_db"

    # Postgres
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/indexer"

    # Curator
    curator_enabled: bool = True
    curator_interval_seconds: int = 300

    # MCP / API
    mcp_host: str = "0.0.0.0"
    mcp_port: int = 8000


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
