from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_path: str = Field(
        default="personal-agent.sqlite3",
        validation_alias="PERSONAL_AGENT_DB_PATH",
    )


class Settings(DatabaseSettings):
    telegram_bot_token: SecretStr
    telegram_allowed_chat_id: str
    openai_api_key: SecretStr
    skills_dirs: list[Path] = Field(default_factory=list)
