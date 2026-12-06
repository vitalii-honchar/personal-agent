from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import Insert, insert
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncEngine

from personal_agent.db import active_main_conversation, conversations
from personal_agent.domain.conversation import Conversation, ConversationType


class ConversationRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def get(self, conversation_id: UUID) -> Conversation | None:
        statement = select(conversations).where(
            conversations.c.id == str(conversation_id)
        )
        async with self._engine.connect() as connection:
            row = (await connection.execute(statement)).mappings().one_or_none()
            return _conversation(row) if row is not None else None

    async def find_page(self, *, offset: int, limit: int) -> list[Conversation]:
        statement = (
            select(conversations)
            .order_by(conversations.c.started_at.desc(), conversations.c.id.desc())
            .offset(offset)
            .limit(limit)
        )
        async with self._engine.connect() as connection:
            rows = (await connection.execute(statement)).mappings()
            return [_conversation(row) for row in rows]

    async def get_chat_id(self, conversation_id: UUID) -> int | None:
        statement = select(conversations.c.chat_id).where(
            conversations.c.id == str(conversation_id)
        )
        async with self._engine.connect() as connection:
            return (await connection.execute(statement)).scalar_one_or_none()

    async def get_or_create_active(self, chat_id: int) -> Conversation:
        lookup = select(conversations).where(
            active_main_conversation, conversations.c.chat_id == chat_id
        )
        async with self._engine.connect() as connection:
            row = (await connection.execute(lookup)).mappings().one_or_none()

        if row is None:
            async with self._engine.begin() as connection:
                conversation = Conversation(chat_id=chat_id)
                statement = _insert(conversation).on_conflict_do_nothing(
                    index_elements=[conversations.c.chat_id],
                    index_where=active_main_conversation,
                )
                await connection.execute(statement)
                row = (await connection.execute(lookup)).mappings().one()

        return _conversation(row)

    async def start_new(self, chat_id: int) -> Conversation:
        conversation = Conversation(chat_id=chat_id)
        async with self._engine.begin() as connection:
            await connection.execute(
                conversations.update()
                .where(active_main_conversation, conversations.c.chat_id == chat_id)
                .values(ended_at=conversation.started_at.isoformat())
            )
            await connection.execute(_insert(conversation))
        return conversation

    async def save(self, conversation: Conversation) -> None:
        statement = _insert(conversation)
        async with self._engine.begin() as connection:
            await connection.execute(
                statement.on_conflict_do_update(
                    index_elements=[conversations.c.id],
                    set_={"agent_execution_id": statement.excluded.agent_execution_id},
                )
            )


def _conversation(row: RowMapping) -> Conversation:
    return Conversation(
        id=UUID(row["id"]),
        started_at=datetime.fromisoformat(row["started_at"]),
        ended_at=datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None,
        conversation_type=ConversationType(row["conversation_type"]),
        chat_id=row["chat_id"],
        agent_execution_id=UUID(row["agent_execution_id"])
        if row["agent_execution_id"]
        else None,
    )


def _insert(conversation: Conversation) -> Insert:
    return insert(conversations).values(
        id=str(conversation.id),
        conversation_type=conversation.conversation_type,
        chat_id=conversation.chat_id,
        agent_execution_id=str(conversation.agent_execution_id)
        if conversation.agent_execution_id
        else None,
        started_at=conversation.started_at.isoformat(),
        ended_at=conversation.ended_at.isoformat() if conversation.ended_at else None,
    )
