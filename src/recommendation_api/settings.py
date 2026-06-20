from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    QDRANT_URL: str = "http://localhost:6333"
    DEFAULT_COLLECTION_NAME: str = "objetivos_curriculares_fing"
    DENSE_EMBEDDING_MODEL: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    SPARSE_EMBEDDING_MODEL: str = "Qdrant/bm25"
    DEFAULT_SEARCH_LIMIT: int = 5
    QDRANT_BATCH_SIZE: int = 128

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
