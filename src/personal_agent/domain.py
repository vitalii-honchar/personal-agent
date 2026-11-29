from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID, uuid7

from pydantic_ai import AgentRetries


@dataclass
class Message:
    conversation_id: UUID
    data: dict[str, Any]
    id: UUID = field(default_factory=uuid7)


@dataclass
class Chat:
    id: UUID = field(default_factory=uuid7)


@dataclass
class Conversation:
    started_at: datetime
    ended_at: datetime | None = None
    id: UUID = field(default_factory=uuid7)


@dataclass
class Agent:
    data: dict[str, Any]
    id: UUID = field(default_factory=uuid7)
