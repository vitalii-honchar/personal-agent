import asyncio
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True)
class RunningAgent:
    name: str
    execution_id: UUID
    started_at: datetime
    retries: int


class RunningAgents:
    def __init__(self) -> None:
        self._agents: dict[str, RunningAgent | None] = {}
        self._lock = asyncio.Lock()

    async def try_start(self, agent_name: str) -> bool:
        async with self._lock:
            if agent_name in self._agents:
                return False
            self._agents[agent_name] = None
            return True

    async def record_start(self, agent: RunningAgent) -> None:
        async with self._lock:
            self._agents[agent.name] = agent

    async def snapshot(self) -> list[RunningAgent]:
        async with self._lock:
            return [agent for agent in self._agents.values() if agent is not None]

    async def finish(self, agent_name: str) -> None:
        async with self._lock:
            del self._agents[agent_name]
