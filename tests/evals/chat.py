import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import count
from uuid import UUID

from aiogram import Bot
from aiogram.types import Chat, Update
from aiogram.types import Message as TelegramMessage

from personal_agent.agent.agent_factory import TextReply
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.agent import AgentExecution, AgentExecutionState
from personal_agent.domain.conversation import Message
from personal_agent.telegram_bot import dispatcher


@dataclass
class EvalChat:
    bot: Bot
    chat_id: int
    conversations: ConversationRepository
    executions: AgentExecutionRepository
    messages: MessageRepository
    _update_ids: count[int] = field(default_factory=lambda: count(1), init=False)

    async def send_message(self, text: str) -> UUID:
        update_id = next(self._update_ids)
        await dispatcher.feed_update(
            self.bot,
            Update(
                update_id=update_id,
                message=TelegramMessage(
                    message_id=update_id,
                    date=datetime.now(UTC),
                    chat=Chat(id=self.chat_id, type="private"),
                    text=text,
                ),
            ),
            telegram_allowed_chat_id=str(self.chat_id),
            conversation_repository=self.conversations,
            execution_repository=self.executions,
            message_repository=self.messages,
        )
        conversation = await self.conversations.get_or_create_active(self.chat_id)
        if conversation.agent_execution_id is None:
            raise AssertionError(f"No execution was queued for {text!r}")
        return conversation.agent_execution_id

    async def wait_for_response(
        self, execution_id: UUID, *, timeout: float = 45
    ) -> str:
        try:
            async with asyncio.timeout(timeout):
                while True:
                    execution = await self._execution(execution_id)
                    if execution.state == AgentExecutionState.COMPLETED:
                        if execution.result is None:
                            raise AssertionError(
                                f"Execution {execution_id} returned no reply"
                            )
                        return TextReply.model_validate(execution.result).text
                    await asyncio.sleep(0.1)
        except TimeoutError:
            raise TimeoutError(
                f"Execution {execution_id} did not deliver a reply within {timeout}s"
            ) from None

    async def history(self, execution_id: UUID) -> list[Message]:
        execution = await self._execution(execution_id)
        execution_ids = await self.executions.history_execution_ids(execution)
        return await self.messages.find_by_execution_ids(
            execution.conversation_id, execution_ids
        )

    async def _execution(self, execution_id: UUID) -> AgentExecution:
        execution = await self.executions.get(execution_id)
        if execution is None:
            raise LookupError(f"Execution {execution_id} was not found")
        return execution
