import json
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from personal_agent import db
from personal_agent.domain import Message


class MessageRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def save(self, message: Message) -> None:
        messages = db.messages
        statement = (
            insert(messages)
            .values(
                id=str(message.id),
                conversation_id=str(message.conversation_id),
                data=json.dumps(message.data),
            )
            .on_conflict_do_nothing(index_elements=[messages.c.id])
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def find_by_conversation_id(self, conversation_id: UUID) -> list[Message]:
        messages = db.messages
        statement = (
            select(messages.c.id, messages.c.data)
            .where(messages.c.conversation_id == str(conversation_id))
            .order_by(messages.c.id)
        )
        async with self._engine.connect() as connection:
            rows = await connection.execute(statement)
            return [
                Message(
                    id=UUID(message_id),
                    conversation_id=conversation_id,
                    data=json.loads(data),
                )
                for message_id, data in rows
            ]
