import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from os import getenv
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from dotenv import dotenv_values

from personal_agent import personal_agent as app
from personal_agent.agent.skills_registry import SkillsRegistry
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.settings import Settings
from personal_agent.telegram_bot import dispatcher

from .chat import EvalChat

CHAT_ID = 100


@pytest.fixture
async def orchestrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[EvalChat]:
    api_key = getenv("OPENAI_API_KEY") or dotenv_values(".env").get("OPENAI_API_KEY")
    if not api_key:
        pytest.fail("Set OPENAI_API_KEY in the environment or .env to run live evals")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, "SkillsRegistry", lambda: SkillsRegistry(skills_dirs=[]))
    monkeypatch.setattr(AiohttpSession, "make_request", AsyncMock(return_value=True))
    ready = asyncio.get_running_loop().create_future()

    async def poll(
        bot: Bot,
        *,
        conversation_repository: ConversationRepository,
        execution_repository: AgentExecutionRepository,
        message_repository: MessageRepository,
        **_context: object,
    ) -> None:
        ready.set_result(
            EvalChat(
                bot,
                CHAT_ID,
                conversation_repository,
                execution_repository,
                message_repository,
            )
        )
        await asyncio.Event().wait()

    monkeypatch.setattr(dispatcher, "start_polling", poll)
    settings = Settings(
        PERSONAL_AGENT_DB_PATH=str(tmp_path / "eval.sqlite3"),  # pyright: ignore[reportCallIssue]
        telegram_bot_token="123:eval",
        telegram_allowed_chat_id=str(CHAT_ID),
        openai_api_key=api_key,
        skills_dirs=[],
    )
    application = asyncio.create_task(app.run(settings))
    try:
        done, _ = await asyncio.wait(
            (ready, application), timeout=10, return_when=asyncio.FIRST_COMPLETED
        )
        if application in done:
            await application
            pytest.fail("Application exited before the eval chat was ready")
        if ready not in done:
            pytest.fail("Application startup timed out")
        yield ready.result()
    finally:
        application.cancel()
        with suppress(asyncio.CancelledError):
            await application
