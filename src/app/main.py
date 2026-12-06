import asyncio
import logging
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from aiogram import Bot
from openai import AsyncOpenAI
from uvicorn import Config, Server

from app.settings import Settings
from inspector.web import create_inspector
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
from personal_agent.telegram_bot import run_telegram_bot


@dataclass(frozen=True)
class AppContext:
    settings: Settings
    repositories: AgentDeps
    running_agents: RunningAgents
    skills_registry: SkillsRegistry


class InspectorServer(Server):
    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        # Stop the web server without replaying the signal during app shutdown.
        handlers = {
            signum: signal.signal(signum, self.handle_exit)
            for signum in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            yield
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings()  # pyright: ignore[reportCallIssue]
    asyncio.run(run(settings))


async def run(settings: Settings) -> None:
    async with (
        init_db(settings.database_path) as engine,
        AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value()) as client,
        Bot(token=settings.telegram_bot_token.get_secret_value()) as bot,
    ):
        context = AppContext(
            settings=settings,
            repositories=AgentDeps(
                AgentRepository(engine),
                AgentExecutionRepository(engine),
                ConversationRepository(engine),
                MessageRepository(engine),
            ),
            running_agents=RunningAgents(),
            skills_registry=SkillsRegistry(),
        )
        context.skills_registry.skills_dirs.extend(settings.skills_dirs)
        await context.skills_registry.reload()
        await seed_orchestrator(context.repositories.agent_repository)
        await run_services(context, bot, client)


async def run_services(context: AppContext, bot: Bot, client: AsyncOpenAI) -> None:
    repositories = context.repositories
    web_app = create_inspector(
        repositories.conversation_repository,
        repositories.execution_repository,
        repositories.message_repository,
        context.skills_registry,
        context.running_agents,
        agents=repositories.agent_repository,
    )
    server = InspectorServer(
        Config(web_app, host="127.0.0.1", port=context.settings.inspector_port)
    )
    worker = AgentExecutionJob(
        execution_repository=repositories.execution_repository,
        agent_repository=repositories.agent_repository,
        message_repository=repositories.message_repository,
        running_agents=context.running_agents,
        agent_factory=AgentFactory(client, context.skills_registry, repositories),
    )
    updates = TelegramUpdateJob(
        bot, repositories.execution_repository, repositories.conversation_repository
    )

    async with asyncio.TaskGroup() as group:
        jobs = (group.create_task(worker.run()), group.create_task(updates.run()))
        telegram = group.create_task(
            run_telegram_bot(
                bot,
                repositories.agent_repository,
                repositories.conversation_repository,
                repositories.execution_repository,
                repositories.message_repository,
                context.running_agents,
                context.skills_registry,
                context.settings.telegram_allowed_chat_id,
                handle_signals=False,
            )
        )
        web = group.create_task(serve_inspector(server))
        try:
            await asyncio.wait((telegram, web), return_when=asyncio.FIRST_COMPLETED)
        finally:
            server.should_exit = True
            telegram.cancel()
            for job in jobs:
                job.cancel()


async def serve_inspector(server: InspectorServer) -> None:
    serving = asyncio.create_task(server.serve())
    try:
        await asyncio.shield(serving)
    except asyncio.CancelledError:
        server.should_exit = True
        await serving
        raise


if __name__ == "__main__":
    main()
