from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum, auto
from typing import Any
from uuid import UUID, uuid7
from openai.types.responses.response_input_param import ResponseInputItemParam


class MessageRole(StrEnum):
    USER = auto()
    ASSISTANT = auto()


@dataclass
class Message:
    conversation_id: UUID
    payload: ResponseInputItemParam
    id: UUID = field(default_factory=uuid7)


@dataclass
class Conversation:
    started_at: datetime
    ended_at: datetime | None = None
    id: UUID = field(default_factory=uuid7)
