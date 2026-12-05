from uuid import UUID

from pydantic import TypeAdapter
from sqlalchemy import func, select, update
from sqlalchemy.dialects.sqlite import Insert, insert
from sqlalchemy.ext.asyncio import AsyncEngine

from personal_agent.db import agents
from personal_agent.domain.agent import Agent, AgentSpec, DynamicToolSpec

agent_spec_adapter = TypeAdapter(AgentSpec)
dynamic_tools_adapter = TypeAdapter(list[DynamicToolSpec])


class AgentRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def create(self, agent: Agent) -> bool:
        statement = (
            _insert(agent)
            .on_conflict_do_nothing(index_elements=[agents.c.name])
            .returning(agents.c.id)
        )
        async with self._engine.begin() as connection:
            return (
                await connection.execute(statement)
            ).scalar_one_or_none() is not None

    async def save(self, agent: Agent) -> None:
        statement = _insert(agent)
        statement = statement.on_conflict_do_update(
            index_elements=[agents.c.name],
            set_={"spec": statement.excluded.spec},
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def update_configuration(
        self,
        name: str,
        instructions: str,
        model: str,
        *,
        tools: list[DynamicToolSpec] | None = None,
    ) -> bool:
        data = func.json_set(
            agents.c.spec, "$.instructions", instructions, "$.model", model
        )
        if tools is not None:
            tools_json = dynamic_tools_adapter.dump_json(tools).decode("utf-8")
            data = func.json_set(data, "$.tools", func.json(tools_json))
        statement = (
            update(agents)
            .where(agents.c.name == name)
            .values(spec=data)
            .returning(agents.c.id)
        )
        async with self._engine.begin() as connection:
            return (
                await connection.execute(statement)
            ).scalar_one_or_none() is not None

    async def find_all(self) -> list[Agent]:
        statement = select(agents).order_by(agents.c.name)
        async with self._engine.connect() as connection:
            rows = await connection.execute(statement)
            return [
                Agent(
                    id=UUID(id), name=name, spec=agent_spec_adapter.validate_json(spec)
                )
                for id, name, spec in rows
            ]

    async def get(self, name: str) -> Agent | None:
        statement = select(agents).where(agents.c.name == name)
        async with self._engine.connect() as connection:
            row = (await connection.execute(statement)).one_or_none()
            if row is None:
                return None
            id, name, spec = row
            return Agent(
                id=UUID(id), name=name, spec=agent_spec_adapter.validate_json(spec)
            )


def _insert(agent: Agent) -> Insert:
    return insert(agents).values(
        id=str(agent.id),
        name=agent.name,
        spec=agent_spec_adapter.dump_json(agent.spec).decode("utf-8"),
    )
