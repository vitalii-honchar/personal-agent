from datetime import UTC, datetime
from uuid import uuid7

import pytest
from httpx2 import ASGITransport, AsyncClient

from personal_agent.agent.running_agents import RunningAgent, RunningAgents
from personal_agent.agent.skills_registry import SkillsRegistry
from personal_agent.domain.agent import (
    ORCHESTRATOR,
    Agent,
    AgentExecution,
    AgentSpec,
    DynamicToolSpec,
)
from personal_agent.domain.conversation import Conversation, ConversationType, Message


@pytest.fixture
async def inspector(repositories, tmp_path):
    from inspector.web import create_inspector

    registry = SkillsRegistry(skills_dirs=[tmp_path])
    running_agents = RunningAgents()
    web_app = create_inspector(
        repositories.conversation_repository,
        repositories.execution_repository,
        repositories.message_repository,
        registry,
        running_agents,
        agents=repositories.agent_repository,
    )
    async with AsyncClient(
        transport=ASGITransport(app=web_app), base_url="http://localhost"
    ) as client:
        yield client, registry, running_agents


async def test_inspector_browses_closed_and_delegated_conversations(
    inspector, repositories
):
    client, _, _ = inspector
    closed = await repositories.conversation_repository.start_new(100)
    active = await repositories.conversation_repository.start_new(100)
    delegated = Conversation(conversation_type=ConversationType.AGENT)
    await repositories.conversation_repository.save(delegated)
    execution = AgentExecution(agent_name=ORCHESTRATOR, conversation_id=closed.id)
    await repositories.execution_repository.save(execution)
    await repositories.message_repository.save_all(
        execution.id,
        [
            Message(
                conversation_id=closed.id,
                payload={"role": "user", "content": "<script>alert(1)</script>"},
            ),
            Message(
                conversation_id=closed.id,
                payload={
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "Saved result",
                },
            ),
        ],
    )

    index = await client.get("/")
    assert index.status_code == 200
    for conversation in (closed, active, delegated):
        assert f"/conversations/{conversation.id}" in index.text

    detail = await client.get(f"/conversations/{closed.id}")
    assert detail.status_code == 200
    for content in (
        str(execution.id),
        "Closed",
        "pending",
        "Saved result",
        "&lt;script&gt;alert(1)&lt;/script&gt;",
    ):
        assert content in detail.text
    assert "<script>alert(1)</script>" not in detail.text
    assert "Saved result" not in (await client.get(f"/conversations/{active.id}")).text
    assert (await client.get(f"/conversations/{uuid7()}")).status_code == 404


async def test_inspector_lists_saved_agents(inspector, repositories):
    client, _, _ = inspector
    agent = Agent(
        name="archive-researcher",
        spec=AgentSpec(
            instructions="Review <primary> sources.",
            model="test-model",
            tools=[
                DynamicToolSpec(
                    name="search_archive",
                    description="Find archival records",
                    parameters={},
                    cmd=["search-archive"],
                )
            ],
        ),
    )
    await repositories.agent_repository.save(agent)

    page = await client.get("/agents")
    assert page.status_code == 200
    for content in (
        ORCHESTRATOR,
        "archive-researcher",
        "test-model",
        str(agent.id),
        "Review &lt;primary&gt; sources.",
        "search_archive",
    ):
        assert content in page.text
    assert page.text.index("archive-researcher") < page.text.index(ORCHESTRATOR)
    assert 'href="http://localhost/agents" aria-current="true"' in page.text


async def test_inspector_reads_loaded_skills_and_live_agent_snapshots(inspector):
    client, registry, running_agents = inspector
    (registry.skills_dirs[0] / "SKILL.md").write_text(
        "---\nname: research\ndescription: Check sources\n---\nRead primary sources.",
        encoding="utf-8",
    )
    await registry.reload()
    skills = await client.get("/skills")
    for content in ("research", "Check sources", "Read primary sources."):
        assert content in skills.text

    execution_id = uuid7()
    await running_agents.try_start("researcher")
    await running_agents.record_start(
        RunningAgent("researcher", execution_id, datetime.now(UTC), retries=2)
    )
    page = await client.get("/running-agents")
    assert 'hx-trigger="every 3s"' in page.text
    assert "researcher" in page.text
    activity = await client.get("/running-agents/activity")
    assert str(execution_id) in activity.text
    assert "<!doctype html>" not in activity.text

    await running_agents.finish("researcher")
    assert str(execution_id) not in (await client.get("/running-agents/activity")).text
