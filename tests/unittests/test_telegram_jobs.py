import asyncio
import json
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid7

import pytest
from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramAPIError
from aiogram.methods import SendMessage, SendRichMessage, SetMyCommands
from aiogram.types import Update
from httpx2 import ASGITransport, AsyncClient

from personal_agent.agent.agent_factory import AgentFactory
from personal_agent.agent.agent_service import AgentService
from personal_agent.agent.running_agents import RunningAgent, RunningAgents
from personal_agent.agent.skills_registry import SkillsRegistry
from personal_agent.domain.agent import (
    ORCHESTRATOR,
    Agent,
    AgentExecution,
    AgentExecutionState,
    AgentSpec,
)
from personal_agent.domain.conversation import Conversation, ConversationType
from personal_agent.job.agent_execution_job import AgentExecutionJob
from personal_agent.job.telegram_update_job import TelegramUpdateJob
from personal_agent.telegram_bot import dispatcher


@pytest.fixture
async def telegram(monkeypatch):
    session = AiohttpSession()
    request = AsyncMock(return_value=True)
    monkeypatch.setattr(session, "make_request", request)
    async with Bot("123:fake", session=session) as bot:
        yield bot, request


def telegram_update(bot, text, chat_id=100):
    return Update.model_validate(
        {
            "update_id": 1,
            "message": {
                "message_id": 2,
                "date": 1767225600,
                "chat": {"id": chat_id, "type": "private"},
                "from": {"id": chat_id, "is_bot": False, "first_name": "Ada"},
                "text": text,
            },
        },
        context={"bot": bot},
    )


async def feed_message(
    bot, repositories, running_agents, text, chat_id=100, *, skills_registry=None
):
    await dispatcher.feed_update(
        bot,
        telegram_update(bot, text, chat_id),
        agent_repository=repositories.agent_repository,
        conversation_repository=repositories.conversation_repository,
        agent_service=AgentService(
            repositories.conversation_repository,
            repositories.execution_repository,
            repositories.message_repository,
        ),
        running_agents=running_agents,
        skills_registry=skills_registry,
        telegram_allowed_chat_id="100",
    )


async def test_telegram_messages_are_queued_and_new_resets_the_active_conversation(
    repositories, telegram
):
    bot, request = telegram
    running = RunningAgents()
    await feed_message(bot, repositories, running, "First message")
    assert "Agent is working" in request.await_args.args[1].text
    original = await repositories.conversation_repository.get_or_create_active(100)
    first_id = original.agent_execution_id
    assert first_id is not None
    await feed_message(bot, repositories, running, "Second message")
    assert "queued" in request.await_args.args[1].text

    active = await repositories.conversation_repository.get_or_create_active(100)
    assert active.id == original.id
    assert active.agent_execution_id != first_id
    messages = await repositories.message_repository.find_by_execution_ids(
        original.id, [first_id, active.agent_execution_id]
    )
    assert [message.payload["content"] for message in messages] == [
        "First message",
        "Second message",
    ]

    await feed_message(bot, repositories, running, "/new")
    reply = request.await_args.args[1]
    assert isinstance(reply, SendRichMessage)
    assert reply.rich_message.html == "<p>✅ <b>Started a new conversation.</b></p>"
    new = await repositories.conversation_repository.get_or_create_active(100)
    assert new.id != original.id
    assert new.agent_execution_id is None


@pytest.mark.parametrize(
    "text", ["Message", "/new", "/agents", "/running_agents", "/skills"]
)
async def test_telegram_denies_commands_and_messages_from_other_chats(
    repositories, telegram, text
):
    bot, request = telegram
    existing = await repositories.conversation_repository.start_new(200)

    await feed_message(bot, repositories, RunningAgents(), text, chat_id=200)

    assert request.await_args.args[1].text == "Access denied"
    assert not await repositories.execution_repository.has_pending(ORCHESTRATOR)
    assert (
        await repositories.conversation_repository.get_or_create_active(200) == existing
    )


async def test_agents_command_lists_saved_agents_without_queueing_work(
    repositories, telegram
):
    bot, request = telegram
    spec = AgentSpec(instructions="Test instructions", model="test-model")
    await repositories.agent_repository.save(Agent(name="zeta <&>", spec=spec))
    await repositories.agent_repository.save(Agent(name="alpha", spec=spec))

    await feed_message(bot, repositories, RunningAgents(), "/agents")

    reply = request.await_args.args[1]
    assert isinstance(reply, SendRichMessage)
    assert reply.rich_message.html == (
        f"<h2>Saved agents (3)</h2><ul><li>alpha</li><li>{ORCHESTRATOR}</li>"
        "<li>zeta &lt;&amp;&gt;</li></ul>"
    )
    assert not await repositories.execution_repository.has_pending(ORCHESTRATOR)


async def test_agents_command_splits_long_lists(repositories, telegram):
    bot, request = telegram
    spec = AgentSpec(instructions="Test instructions", model="test-model")
    names = ["&" * 9000, "z" * 3000]
    for name in names:
        await repositories.agent_repository.save(Agent(name=name, spec=spec))

    await feed_message(bot, repositories, RunningAgents(), "/agents")

    replies = [call.args[1].rich_message.html for call in request.await_args_list]
    assert len(replies) == 2
    assert all(len(reply.encode()) <= 32768 for reply in replies)
    assert all(reply.startswith("<h2>Saved agents (3)</h2><ul>") for reply in replies)
    assert "".join(replies).count("&amp;") == len(names[0])
    assert f"<li>{ORCHESTRATOR}</li><li>{names[1]}</li>" in replies[-1]


async def test_skills_command_reloads_catalogue_without_queueing_work(
    repositories, telegram, tmp_path
):
    bot, request = telegram
    registry = SkillsRegistry([tmp_path])
    running = RunningAgents()

    await feed_message(bot, repositories, running, "/skills", skills_registry=registry)

    reply = request.await_args.args[1]
    assert isinstance(reply, SendRichMessage)
    html = reply.rich_message.html
    assert html is not None
    assert "No skills are available" in html
    (tmp_path / "SKILL.md").write_text(
        '---\nname: "research <&>"\ndescription: "Find <sources> & evidence"\n---\n'
        "Skill instructions\n",
        encoding="utf-8",
    )

    await feed_message(bot, repositories, running, "/skills", skills_registry=registry)

    reply = request.await_args.args[1]
    assert isinstance(reply, SendRichMessage)
    html = reply.rich_message.html
    assert html is not None
    assert "<ul><li>research &lt;&amp;&gt;</li></ul>" in html
    assert "Find &lt;sources&gt; &amp; evidence" not in html
    assert "Skill instructions" not in html
    assert not await repositories.execution_repository.has_pending(ORCHESTRATOR)


async def test_running_agents_command_displays_active_attempt_details(
    repositories, telegram
):
    bot, request = telegram
    running = RunningAgents()
    started = datetime(2026, 1, 1, tzinfo=UTC)
    execution_id = uuid7()
    assert await running.try_start(ORCHESTRATOR)
    assert not await running.try_start(ORCHESTRATOR)
    await feed_message(bot, repositories, running, "/running_agents")
    assert "No agents" in request.await_args.args[1].rich_message.html

    await running.record_start(RunningAgent(ORCHESTRATOR, execution_id, started, 2))
    await feed_message(bot, repositories, running, "/running_agents")

    reply = request.await_args.args[1]
    assert isinstance(reply, SendRichMessage)
    assert reply.rich_message.html == (
        f"<h2>Running agents (1)</h2><h3>{ORCHESTRATOR}</h3>"
        f'<p>Started <tg-time unix="{int(started.timestamp())}" format="dT">'
        "2026-01-01 00:00:00 UTC</tg-time> · 2 retries</p>"
        f"<details><summary>Execution ID</summary><p><code>{execution_id}</code>"
        "</p></details>"
    )


async def test_delivery_keeps_failed_replies_pending_and_uses_original_chat(
    repositories, telegram
):
    bot, request = telegram
    conversations = repositories.conversation_repository
    executions = repositories.execution_repository
    original = await conversations.start_new(100)
    other = await conversations.start_new(200)
    await conversations.start_new(100)
    no_chat = Conversation(conversation_type=ConversationType.AGENT)
    await conversations.save(no_chat)
    rich = AgentExecution(
        ORCHESTRATOR,
        original.id,
        state=AgentExecutionState.EXECUTED,
        result={"text": "**Hello**"},
    )
    empty = AgentExecution(ORCHESTRATOR, other.id, state=AgentExecutionState.EXECUTED)
    unroutable = AgentExecution(
        ORCHESTRATOR, no_chat.id, state=AgentExecutionState.EXECUTED
    )
    for execution in (rich, empty, unroutable):
        await executions.save(execution)

    error = TelegramAPIError(SendMessage(chat_id=100, text="Hello"), "forced failure")
    request.side_effect = [error, True, True]
    job = TelegramUpdateJob(bot, executions, conversations)

    await job.deliver_pending()

    assert await executions.pending_telegram_replies() == [rich, unroutable]
    assert (await executions.get(empty.id)).state == AgentExecutionState.COMPLETED
    rich_message, fallback = [call.args[1] for call in request.await_args_list]
    assert isinstance(rich_message, SendRichMessage)
    assert rich_message.chat_id == 100
    assert rich_message.rich_message.markdown == "**Hello**"
    assert isinstance(fallback, SendMessage)
    assert fallback.chat_id == 200
    assert "couldn't generate a reply" in fallback.text

    await job.deliver_pending()

    assert await executions.pending_telegram_replies() == [unroutable]
    assert request.await_args.args[1] == rich_message
    assert request.await_count == 3


async def test_worker_persists_retry_attempt_and_completes_dispatched_agent(
    repositories, tmp_path, text_response
):
    agents = repositories.agent_repository
    executions = repositories.execution_repository
    messages = repositories.message_repository
    await agents.create(Agent(AgentSpec("Research", "test-model"), "researcher"))
    await agents.create(Agent(AgentSpec("Busy", "test-model"), "busy"))
    conversation = await repositories.conversation_repository.start_new(100)
    busy = AgentExecution("busy", conversation.id)
    previous_attempt = datetime.now(UTC) - timedelta(minutes=2)
    execution = AgentExecution(
        "researcher", conversation.id, executed_at=previous_attempt
    )
    await executions.save(busy)
    await executions.save(execution)
    model = AsyncMock()
    running = RunningAgents()
    await running.try_start("busy")

    async def parse(**_request):
        (active,) = await running.snapshot()
        assert active.execution_id == execution.id
        assert active.retries == 1
        attempt = await executions.get(execution.id)
        assert attempt.retries == 1
        assert attempt.state == AgentExecutionState.PENDING
        return text_response("Found it")

    model.responses.parse.side_effect = parse
    job = AgentExecutionJob(
        executions,
        agents,
        messages,
        AgentFactory(model, SkillsRegistry([tmp_path]), repositories),
        running,
        poll_interval=0.01,
    )
    worker = asyncio.create_task(job.run())
    try:
        async with asyncio.timeout(3):
            while (
                stored := await executions.get(execution.id)
            ).state == AgentExecutionState.PENDING:
                await asyncio.sleep(0.01)
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker

    assert stored.state == AgentExecutionState.COMPLETED
    assert stored.executed_at > previous_attempt
    assert stored.retries == 1
    assert stored.result == {"text": "Found it"}
    assert all(
        tool["type"] == "function"
        for tool in model.responses.parse.await_args.kwargs["tools"]
    )
    assert await executions.get(busy.id) == busy
    assert await running.snapshot() == []
    (reply,) = await messages.find_by_execution_ids(conversation.id, [execution.id])
    assert json.loads(reply.payload["content"][0]["text"]) == {"text": "Found it"}


async def test_failed_orchestrator_attempt_stays_pending_and_releases_the_agent(
    repositories, tmp_path
):
    executions = repositories.execution_repository
    conversation = await repositories.conversation_repository.start_new(100)
    execution = AgentExecution(ORCHESTRATOR, conversation.id)
    await executions.save(execution)

    model = AsyncMock()
    model.responses.parse.side_effect = [RuntimeError("model unavailable")]
    running = RunningAgents()
    job = AgentExecutionJob(
        executions,
        repositories.agent_repository,
        repositories.message_repository,
        AgentFactory(model, SkillsRegistry([tmp_path]), repositories),
        running,
    )
    await running.try_start(ORCHESTRATOR)

    await job._run_execution(execution)

    stored = await executions.get(execution.id)
    assert stored.state == AgentExecutionState.PENDING
    assert stored.executed_at is not None
    assert stored.retries == 0
    assert await running.snapshot() == []
    assert await running.try_start(ORCHESTRATOR)
    assert (
        await executions.pending_executions(
            retry_before=datetime.now(UTC) - timedelta(minutes=1)
        )
        == []
    )


async def test_application_starts_workers_and_delivers_a_reply(
    tmp_path, telegram, text_response, monkeypatch
):
    from app import main as app
    from app.settings import Settings

    bot, request = telegram
    model = AsyncMock()
    model.__aenter__.return_value = model
    cited_reply = (
        "Python 3.14.0 was released on October 7, 2025 "
        "([Python.org](https://www.python.org/downloads/release/python-3140/))."
    )
    model.responses.parse.return_value = text_response(cited_reply)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SKILLS_DIRS", raising=False)
    (tmp_path / ".env").write_text(
        "SKILLS_DIRS='[\"~/extra/skills\"]'\n", encoding="utf-8"
    )
    for directory, name in [(".agents/skills", "project"), ("extra/skills", "extra")]:
        skills_dir = tmp_path / directory
        skills_dir.mkdir(parents=True)
        (skills_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} skills\n---\n", encoding="utf-8"
        )
    delivered = asyncio.Event()
    inspected = asyncio.Event()
    incoming = []

    async def accept_request(_bot, method, **_kwargs):
        incoming.append(method)
        if isinstance(method, SendRichMessage) and method.rich_message.markdown:
            delivered.set()
        return True

    async def poll(
        polling_bot, *, close_bot_session, handle_as_tasks, handle_signals, **context
    ):
        assert polling_bot is bot
        assert close_bot_session is False
        assert handle_as_tasks is False
        assert handle_signals is False
        (registration,) = incoming
        assert isinstance(registration, SetMyCommands)
        assert registration.scope is None
        assert registration.language_code is None
        assert [command.command for command in registration.commands] == [
            "new",
            "agents",
            "running_agents",
            "skills",
        ]
        await dispatcher.feed_update(bot, telegram_update(bot, "/skills"), **context)
        await dispatcher.feed_update(
            bot, telegram_update(bot, "When was Python 3.14.0 released?"), **context
        )
        await inspected.wait()

    async def serve(server):
        await delivered.wait()
        async with AsyncClient(
            transport=ASGITransport(app=server.config.app), base_url="http://localhost"
        ) as client:
            response = await client.get("/")
            assert response.status_code == 200
            assert "/conversations/" in response.text
            assert "extra" in (await client.get("/skills")).text
        inspected.set()
        while not server.should_exit:
            await asyncio.sleep(0.01)

    request.side_effect = accept_request
    monkeypatch.setattr(app, "AsyncOpenAI", lambda *, api_key: model)
    monkeypatch.setattr(app, "Bot", lambda *, token: bot)
    monkeypatch.setattr(dispatcher, "start_polling", poll)
    monkeypatch.setattr(app.Server, "serve", serve)
    # Pydantic accepts the settings option and validation alias at runtime.
    settings = Settings(
        PERSONAL_AGENT_DB_PATH=str(tmp_path / "app.sqlite3"),  # pyright: ignore[reportCallIssue]
        openai_api_key="test-key",
        telegram_bot_token="123:fake",
        telegram_allowed_chat_id="100",
    )

    async with asyncio.timeout(5):
        await app.run(settings)

    (acknowledgement,) = [
        method for method in incoming if isinstance(method, SendMessage)
    ]
    catalogue, reply = [
        method for method in incoming if isinstance(method, SendRichMessage)
    ]
    model_request = model.responses.parse.await_args.kwargs
    instructions = model_request["instructions"]
    assert {"type": "web_search"} in model_request["tools"]
    assert any(
        tool["type"] == "function" and tool["name"] == "get_agents"
        for tool in model_request["tools"]
    )
    assert "Agent is working" in acknowledgement.text
    assert catalogue.chat_id == 100
    html = catalogue.rich_message.html
    assert html is not None
    for name in ("project", "extra"):
        assert f"<li>{name}</li>" in html
        assert f"<name>{name}</name>" in instructions
    assert reply.chat_id == 100
    assert reply.rich_message.markdown == cited_reply


async def test_application_stops_telegram_polling_when_inspector_exits(
    tmp_path, telegram, monkeypatch
):
    from app import main as app
    from app.settings import Settings

    bot, _ = telegram
    polling = asyncio.Event()
    stopped = asyncio.Event()

    async def poll(**_kwargs):
        polling.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def serve(_server):
        await polling.wait()

    monkeypatch.setattr(dispatcher, "_polling", poll)
    monkeypatch.setattr(app, "Bot", lambda *, token: bot)
    monkeypatch.setattr(app.Server, "serve", serve)
    settings = Settings(
        PERSONAL_AGENT_DB_PATH=str(tmp_path / "app.sqlite3"),  # pyright: ignore[reportCallIssue]
        openai_api_key="test-key",
        telegram_bot_token="123:fake",
        telegram_allowed_chat_id="100",
    )

    async with asyncio.timeout(5):
        await app.run(settings)

    assert stopped.is_set()
