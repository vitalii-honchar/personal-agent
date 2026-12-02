from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid7


@dataclass
class Agent:
    data: dict[str, Any]
    id: UUID = field(default_factory=uuid7)
