from dataclasses import dataclass, field
from uuid import UUID, uuid7

from personal_agent.agent.tool.subagent_tool import SubagentToolSpec


@dataclass
class AgentSpec:
    instructions: str
    model: str
    tools: list[SubagentToolSpec] = field(default_factory=list)


@dataclass
class Agent:
    data: AgentSpec
    id: UUID = field(default_factory=uuid7)
