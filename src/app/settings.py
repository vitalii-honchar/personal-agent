from pathlib import Path

from pydantic import Field, SecretStr

from personal_agent.db.settings import DatabaseSettings


class Settings(DatabaseSettings):
    telegram_bot_token: SecretStr
    telegram_allowed_chat_id: str
    openai_api_key: SecretStr
    skills_dirs: list[Path] = Field(default_factory=list)
    inspector_port: int = Field(default=8000, ge=1, le=65535)
