import asyncio
import logging
from dataclasses import dataclass

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiogram.types import InputRichMessage

from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.domain.agent import AgentExecutionState

logger = logging.getLogger(__name__)


@dataclass
class TelegramUpdateJob:
    bot: Bot
    execution_repository: AgentExecutionRepository
    conversation_repository: ConversationRepository
    poll_interval: float = 1.0

    async def run(self) -> None:
        while True:
            await self.deliver_pending()
            await asyncio.sleep(self.poll_interval)

    async def deliver_pending(self) -> None:
        for execution in await self.execution_repository.pending_telegram_replies():
            chat_id = await self.conversation_repository.get_chat_id(
                execution.conversation_id
            )
            if chat_id is None:
                continue
            reply = (execution.result or {}).get("text")
            try:
                if reply:
                    await self.bot.send_rich_message(
                        chat_id, InputRichMessage(markdown=reply)
                    )
                else:
                    await self.bot.send_message(chat_id, "I couldn't generate a reply.")
            except TelegramAPIError:
                logger.warning(
                    "Could not send Telegram reply for execution %s",
                    execution.id,
                    exc_info=True,
                )
                continue
            execution.state = AgentExecutionState.COMPLETED
            await self.execution_repository.save(execution)
