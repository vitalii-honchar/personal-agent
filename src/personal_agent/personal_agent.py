import asyncio
import logging

from aiogram import Bot
from openai import AsyncOpenAI

from personal_agent.agent.agent_factory import create_orchestrator_agent
from personal_agent.agent.skills_registry import SkillsRegistry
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
        async with AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value()
        ) as client:
            bot = Bot(token=settings.telegram_bot_token.get_secret_value())
            skills_registry = SkillsRegistry(settings.skills_dir)
            agent_repository = AgentRepository(engine)
            message_repository = MessageRepository(engine)

            agent_execution_job = 

            orchestrator_agent = create_orchestrator_agent(
                client=client,
                agent_repository=AgentRepository(engine),
                skills_registry=skills_registry,
            )
            await run_telegram_bot(
                bot,
                MessageRepository(engine),
                ConversationRepository(engine),
                orchestrator_agent,
                settings.telegram_allowed_chat_id,
            )
