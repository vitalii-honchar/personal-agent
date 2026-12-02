from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID, uuid7

type AgentModel = Literal["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, object]


@dataclass
class SubagentToolSpec(ToolSpec):
    cmd: list[str]


@dataclass
class AgentSpec:
    instructions: str
    model: str
    tools: list[SubagentToolSpec] = field(default_factory=list)


@dataclass
class Agent:
    data: AgentSpec
    id: UUID = field(default_factory=uuid7)
