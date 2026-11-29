import asyncio
import logging

from aiogram import Bot

from personal_agent.agent.orchestrator_agent import orchestrator_agent
from personal_agent.db import init_db
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.settings import Settings
from personal_agent.telegram_bot import run_telegram_bot


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings()  # pyright: ignore[reportCallIssue]
    asyncio.run(run(settings))


async def run(settings: Settings) -> None:
    async with init_db(settings.database_path) as engine:
        bot = Bot(token=settings.telegram_bot_token.get_secret_value())
        await run_telegram_bot(
            bot,
            MessageRepository(engine),
            ConversationRepository(engine),
            AgentRepository(engine),
            orchestrator_agent,
            settings.telegram_allowed_chat_id,
        )
