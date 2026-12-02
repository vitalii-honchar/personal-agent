import json
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from personal_agent.db import agents
from personal_agent.domain.agent import Agent


class AgentRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def save(self, agent: Agent) -> None:
        statement = insert(agents).values(id=str(agent.id), data=json.dumps(agent.data))
        statement = statement.on_conflict_do_update(
            index_elements=[agents.c.id],
            set_={"data": statement.excluded.data},
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def find_all(self) -> list[Agent]:
        statement = select(agents.c.id, agents.c.data).order_by(agents.c.id)
        async with self._engine.connect() as connection:
            rows = await connection.execute(statement)
            return [
                Agent(id=UUID(agent_id), data=json.loads(data))
                for agent_id, data in rows
            ]

    async def get(self, id: UUID) -> Agent | None:
        statement = select(agents.c.id, agents.c.data).where(agents.c.id == str(id))
        async with self._engine.connect() as connection:
            row = (await connection.execute(statement)).one_or_none()
            if row is None:
                return None
            agent_id, data = row
            return Agent(id=UUID(agent_id), data=json.loads(data))
