from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID, uuid7

from openai.types.responses.response_input_param import ResponseInputItemParam


@dataclass
class Message:
    conversation_id: UUID
    payload: ResponseInputItemParam
    id: UUID = field(default_factory=uuid7)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class Conversation:
    started_at: datetime
    ended_at: datetime | None = None
    id: UUID = field(default_factory=uuid7)
