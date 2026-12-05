from collections import defaultdict
from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from personal_agent.db import messages
from personal_agent.domain.conversation import Message


class MessageRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def has_messages(self, execution_id: UUID) -> bool:
        statement = (
            select(messages.c.id)
            .where(messages.c.execution_id == str(execution_id))
            .limit(1)
        )
        async with self._engine.connect() as connection:
            return (
                await connection.execute(statement)
            ).scalar_one_or_none() is not None

    async def find_by_execution_ids(
        self, conversation_id: UUID, execution_ids: list[UUID]
    ) -> list[Message]:
        statement = (
            select(messages)
            .where(
                messages.c.execution_id.in_(
                    [str(execution_id) for execution_id in execution_ids]
                )
            )
            .order_by(messages.c.id)
        )
        by_execution: dict[str, list[Message]] = defaultdict(list)
        async with self._engine.connect() as connection:
            for row in (await connection.execute(statement)).mappings():
                by_execution[row["execution_id"]].append(
                    Message(
                        id=UUID(row["id"]),
                        conversation_id=conversation_id,
                        payload=row["payload"],
                        created_at=datetime.fromisoformat(row["created_at"]),
                    )
                )
        return [
            message
            for execution_id in execution_ids
            for message in by_execution[str(execution_id)]
        ]

    async def save_all(
        self,
        execution_id: UUID,
        new_messages: list[Message],
    ) -> None:
        if not new_messages:
            return
        async with self._engine.begin() as connection:
            await connection.execute(
                messages.insert(),
                [
                    {
                        "id": str(message.id),
                        "execution_id": str(execution_id),
                        "payload": message.payload,
                        "created_at": message.created_at.isoformat(),
                    }
                    for message in new_messages
                ],
            )
