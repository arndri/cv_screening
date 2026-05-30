from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "local"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    frontend_port: int = 5173

    database_url: str

    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 25

    openai_api_key: str = ""
    deepseek_api_key: str = ""
    primary_llm_provider: str = "openai"
    openai_model: str = "gpt-5-mini"
    deepseek_model: str = "deepseek-v4-flash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
