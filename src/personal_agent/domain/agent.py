from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum, auto
from typing import Any
from uuid import UUID, uuid7


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, object]


@dataclass
class DynamicToolSpec(ToolSpec):
    cmd: list[str]


@dataclass
class AgentSpec:
    instructions: str
    model: str
    tools: list[DynamicToolSpec] = field(default_factory=list)


ORCHESTRATOR = "orchestrator"


@dataclass
class Agent:
    spec: AgentSpec
    name: str
    id: UUID = field(default_factory=uuid7)


class AgentExecutionState(StrEnum):
    PENDING = auto()
    EXECUTED = auto()
    COMPLETED = auto()
    FAILED = auto()


@dataclass
class AgentExecution:
    agent_name: str
    conversation_id: UUID
    id: UUID = field(default_factory=uuid7)
    state: AgentExecutionState = AgentExecutionState.PENDING
    result: dict[str, Any] | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    executed_at: datetime | None = None
    retries: int = 0
