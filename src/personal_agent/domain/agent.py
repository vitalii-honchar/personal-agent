from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum, auto
from typing import Any
from uuid import UUID, uuid7

from personal_agent.agent.tool.subagent_tool import DynamicToolSpec


@dataclass
class AgentSpec:
    instructions: str
    model: str
    tools: list[DynamicToolSpec] = field(default_factory=list)


@dataclass
class Agent:
    spec: AgentSpec
    id: UUID = field(default_factory=uuid7)


class AgentExecutionState(StrEnum):
    PENDING = auto()
    COMPLETED = auto()


@dataclass
class AgentExecution:
    agent_id: UUID
    conversation_id: UUID
    state: AgentExecutionState
    result: dict[str, Any]
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
