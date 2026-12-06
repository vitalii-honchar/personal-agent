from datetime import datetime
from uuid import UUID

from sqlalchemy import exists, func, or_, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncEngine

from personal_agent.db import agent_executions as executions
from personal_agent.domain.agent import (
    ORCHESTRATOR,
    AgentExecution,
    AgentExecutionState,
)


class AgentExecutionRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def save(self, execution: AgentExecution) -> None:
        statement = insert(executions).values(
            id=str(execution.id),
            agent_name=execution.agent_name,
            conversation_id=str(execution.conversation_id),
            state=execution.state,
            result=execution.result,
            created_at=execution.created_at.isoformat(),
            executed_at=execution.executed_at.isoformat()
            if execution.executed_at
            else None,
            retries=execution.retries,
        )
        statement = statement.on_conflict_do_update(
            index_elements=[executions.c.id],
            set_={
                "state": statement.excluded.state,
                "result": statement.excluded.result,
                "executed_at": statement.excluded.executed_at,
                "retries": statement.excluded.retries,
            },
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def get(self, execution_id: UUID) -> AgentExecution | None:
        async with self._engine.connect() as connection:
            statement = select(executions).where(executions.c.id == str(execution_id))
            row = (await connection.execute(statement)).mappings().one_or_none()
            return _execution(row) if row is not None else None

    async def find_by_conversation(
        self, conversation_id: UUID, *, offset: int, limit: int
    ) -> list[AgentExecution]:
        statement = (
            select(executions)
            .where(executions.c.conversation_id == str(conversation_id))
            .order_by(executions.c.sequence.desc())
            .offset(offset)
            .limit(limit)
        )
        async with self._engine.connect() as connection:
            rows = (await connection.execute(statement)).mappings()
            return [_execution(row) for row in rows]

    async def has_pending(self, agent_name: str) -> bool:
        statement = select(
            exists().where(
                executions.c.agent_name == agent_name,
                executions.c.state == AgentExecutionState.PENDING,
            )
        )
        async with self._engine.connect() as connection:
            return (await connection.execute(statement)).scalar_one()

    async def pending_executions(
        self, *, retry_before: datetime, limit: int = 20
    ) -> list[AgentExecution]:
        oldest_pending_by_agent = (
            select(func.min(executions.c.sequence))
            .where(executions.c.state == AgentExecutionState.PENDING)
            .group_by(executions.c.agent_name)
        )
        statement = (
            select(executions)
            .where(
                executions.c.sequence.in_(oldest_pending_by_agent),
                or_(
                    executions.c.executed_at.is_(None),
                    executions.c.executed_at <= retry_before.isoformat(),
                ),
            )
            .order_by(
                executions.c.executed_at.desc().nulls_first(), executions.c.sequence
            )
            .limit(limit)
        )
        async with self._engine.connect() as connection:
            rows = (await connection.execute(statement)).mappings()
            return [_execution(row) for row in rows]

    async def pending_telegram_replies(self) -> list[AgentExecution]:
        statement = (
            select(executions)
            .where(
                executions.c.agent_name == ORCHESTRATOR,
                executions.c.state == AgentExecutionState.EXECUTED,
            )
            .order_by(executions.c.sequence)
        )
        async with self._engine.connect() as connection:
            rows = (await connection.execute(statement)).mappings()
            return [_execution(row) for row in rows]

    async def history_execution_ids(self, execution: AgentExecution) -> list[UUID]:
        sequence = (
            select(executions.c.sequence)
            .where(executions.c.id == str(execution.id))
            .correlate(None)
            .scalar_subquery()
        )
        statement = (
            select(executions.c.id)
            .where(
                executions.c.conversation_id == str(execution.conversation_id),
                or_(
                    executions.c.id == str(execution.id),
                    (executions.c.sequence < sequence)
                    & executions.c.state.in_(
                        (AgentExecutionState.EXECUTED, AgentExecutionState.COMPLETED)
                    ),
                ),
            )
            .order_by(executions.c.sequence)
        )
        async with self._engine.connect() as connection:
            ids = (await connection.execute(statement)).scalars()
            return [UUID(execution_id) for execution_id in ids]


def _execution(row: RowMapping) -> AgentExecution:
    return AgentExecution(
        id=UUID(row["id"]),
        agent_name=row["agent_name"],
        conversation_id=UUID(row["conversation_id"]),
        state=AgentExecutionState(row["state"]),
        result=row["result"],
        created_at=datetime.fromisoformat(row["created_at"]),
        executed_at=datetime.fromisoformat(row["executed_at"])
        if row["executed_at"]
        else None,
        retries=row["retries"],
    )
