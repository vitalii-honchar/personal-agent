from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import Insert, insert
from sqlalchemy.ext.asyncio import AsyncEngine

from personal_agent.db import conversations
from personal_agent.domain.conversation import Conversation


class ConversationRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def get_or_create_active(self) -> Conversation:
        active = conversations.c.ended_at.is_(None)
        lookup = select(conversations).where(active)
        async with self._engine.connect() as connection:
            row = (await connection.execute(lookup)).mappings().one_or_none()

        if row is None:
            async with self._engine.begin() as connection:
                conversation = Conversation(started_at=datetime.now(UTC))
                statement = _insert_conversation(conversation).on_conflict_do_nothing(
                    index_elements=[active],
                    index_where=active,
                )
                await connection.execute(statement)
                row = (await connection.execute(lookup)).mappings().one()

        return Conversation(
            id=UUID(row["id"]),
            started_at=datetime.fromisoformat(row["started_at"]),
        )

    async def start_new(self) -> Conversation:
        async with self._engine.begin() as connection:
            conversation = Conversation(started_at=datetime.now(UTC))
            await connection.execute(
                conversations.update()
                .where(conversations.c.ended_at.is_(None))
                .values(ended_at=conversation.started_at.isoformat())
            )
            await connection.execute(_insert_conversation(conversation))
        return conversation


def _insert_conversation(conversation: Conversation) -> Insert:
    return insert(conversations).values(
        id=str(conversation.id),
        started_at=conversation.started_at.isoformat(),
    )
