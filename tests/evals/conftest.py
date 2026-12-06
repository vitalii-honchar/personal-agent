import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from os import getenv
from pathlib import Path

import pytest
from dotenv import dotenv_values
from openai import AsyncOpenAI

from personal_agent.agent.agent_factory import AgentFactory, seed_orchestrator
from personal_agent.agent.agent_service import AgentService
from personal_agent.agent.running_agents import RunningAgents
from personal_agent.agent.skills_registry import SkillsRegistry
from personal_agent.agent.tool.agent_tools import AgentDeps
from personal_agent.db import init_db
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.conversation import Conversation
from personal_agent.job.agent_execution_job import AgentExecutionJob

from .chat import EvalChat


@pytest.fixture
async def orchestrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[EvalChat]:
    api_key = getenv("OPENAI_API_KEY") or dotenv_values(".env").get("OPENAI_API_KEY")
    if not api_key:
        pytest.fail("Set OPENAI_API_KEY in the environment or .env to run live evals")

    monkeypatch.chdir(tmp_path)
    async with (
        init_db(tmp_path / "eval.sqlite3") as engine,
        AsyncOpenAI(api_key=api_key) as client,
    ):
        repositories = AgentDeps(
            AgentRepository(engine),
            AgentExecutionRepository(engine),
            ConversationRepository(engine),
            MessageRepository(engine),
        )
        await seed_orchestrator(repositories.agent_repository)
        conversation = Conversation()
        await repositories.conversation_repository.save(conversation)
        agent_service = AgentService(
            repositories.conversation_repository,
            repositories.execution_repository,
            repositories.message_repository,
        )
        worker = AgentExecutionJob(
            execution_repository=repositories.execution_repository,
            agent_repository=repositories.agent_repository,
            message_repository=repositories.message_repository,
            agent_factory=AgentFactory(
                client, SkillsRegistry(skills_dirs=[]), repositories
            ),
            running_agents=RunningAgents(),
        )
        task = asyncio.create_task(worker.run())
        try:
            yield EvalChat(
                conversation,
                agent_service,
                repositories.execution_repository,
                repositories.message_repository,
            )
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
