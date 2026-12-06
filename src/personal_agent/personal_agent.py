import asyncio
import logging

from aiogram import Bot
from openai import AsyncOpenAI

from personal_agent.agent.agent_factory import AgentFactory, seed_orchestrator
from personal_agent.agent.running_agents import RunningAgents
from personal_agent.agent.skills_registry import SkillsRegistry
from personal_agent.agent.tool.agent_tools import AgentDeps
from personal_agent.db import init_db
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.job.agent_execution_job import AgentExecutionJob
from personal_agent.job.telegram_update_job import TelegramUpdateJob
from personal_agent.settings import Settings
from personal_agent.telegram_bot import run_telegram_bot


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings()  # pyright: ignore[reportCallIssue]
    asyncio.run(run(settings))


async def run(settings: Settings) -> None:
    async with (
        init_db(settings.database_path) as engine,
        AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value()) as client,
    ):
        agent_repository = AgentRepository(engine)
        execution_repository = AgentExecutionRepository(engine)
        conversation_repository = ConversationRepository(engine)
        message_repository = MessageRepository(engine)
        running_agents = RunningAgents()
        skills_registry = SkillsRegistry()
        skills_registry.skills_dirs.extend(settings.skills_dirs)
        await seed_orchestrator(agent_repository)
        job = AgentExecutionJob(
            execution_repository=execution_repository,
            agent_repository=agent_repository,
            message_repository=message_repository,
            running_agents=running_agents,
            agent_factory=AgentFactory(
                client,
                skills_registry,
                AgentDeps(
                    agent_repository,
                    execution_repository,
                    conversation_repository,
                    message_repository,
                ),
            ),
        )

        async with (
            Bot(token=settings.telegram_bot_token.get_secret_value()) as bot,
            asyncio.TaskGroup() as group,
        ):
            worker = group.create_task(job.run())
            updates = group.create_task(
                TelegramUpdateJob(
                    bot, execution_repository, conversation_repository
                ).run()
            )
            try:
                await run_telegram_bot(
                    bot,
                    agent_repository,
                    conversation_repository,
                    execution_repository,
                    message_repository,
                    running_agents,
                    skills_registry,
                    settings.telegram_allowed_chat_id,
                )
            finally:
                worker.cancel()
                updates.cancel()
