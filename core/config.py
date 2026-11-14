from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_NAME: str = "Enterprise AI Middleware Platform"
    APP_ENV: str = "development"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    DEBUG: bool = True

    # Security
    SECRET_SALT: str = "enterprise_salt_for_masking_v1"

    # Local Ollama & LLM Configuration
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen3.5:9b"
    TIKTOKEN_ENCODING: str = "cl100k_base"
    MAX_PROMPT_TOKENS: int = 4096

    # Local Embeddings & Vector Database
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    COLLECTION_NAME: str = "crm_interactions"

    # Data paths
    CRM_DATASET_DIR: str = "crm dataset"
    DATA_DIR: str = "./data"


settings = Settings()
