from uuid import UUID

from pydantic import TypeAdapter
from sqlalchemy import func, select, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from personal_agent.agent.tool.subagent_tool import SubagentToolSpec
from personal_agent.db import agents
from personal_agent.domain.agent import Agent, AgentSpec

agent_spec_adapter = TypeAdapter(AgentSpec)
subagent_tools_adapter = TypeAdapter(list[SubagentToolSpec])


class AgentRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def save(self, agent: Agent) -> None:
        statement = insert(agents).values(
            id=str(agent.id),
            data=agent_spec_adapter.dump_json(agent.data).decode("utf-8"),
        )
        statement = statement.on_conflict_do_update(
            index_elements=[agents.c.id],
            set_={"data": statement.excluded.data},
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def update_configuration(
        self,
        id: UUID,
        instructions: str,
        model: str,
        *,
        tools: list[SubagentToolSpec] | None = None,
    ) -> bool:
        data = func.json_set(
            agents.c.data, "$.instructions", instructions, "$.model", model
        )
        if tools is not None:
            tools_json = subagent_tools_adapter.dump_json(tools).decode("utf-8")
            data = func.json_set(data, "$.tools", func.json(tools_json))
        statement = (
            update(agents)
            .where(agents.c.id == str(id))
            .values(data=data)
            .returning(agents.c.id)
        )
        async with self._engine.begin() as connection:
            return (
                await connection.execute(statement)
            ).scalar_one_or_none() is not None

    async def find_all(self) -> list[Agent]:
        statement = select(agents.c.id, agents.c.data).order_by(agents.c.id)
        async with self._engine.connect() as connection:
            rows = await connection.execute(statement)
            return [
                Agent(id=UUID(agent_id), data=agent_spec_adapter.validate_json(data))
                for agent_id, data in rows
            ]

    async def get(self, id: UUID) -> Agent | None:
        statement = select(agents.c.id, agents.c.data).where(agents.c.id == str(id))
        async with self._engine.connect() as connection:
            row = (await connection.execute(statement)).one_or_none()
            if row is None:
                return None
            agent_id, data = row
            return Agent(id=UUID(agent_id), data=agent_spec_adapter.validate_json(data))
