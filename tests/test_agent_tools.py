import json
from datetime import UTC, datetime
from uuid import uuid7

import pytest

from personal_agent.agent.tool.agent_tools import (
    create_agent,
    execute_agent,
    get_agent,
    get_agent_execution,
    get_agents,
    update_agent,
)
from personal_agent.agent.tool.tool import RunContext, ToolFailed
from personal_agent.domain.agent import ORCHESTRATOR, AgentExecutionState


@pytest.fixture
def run_context(repositories):
    return RunContext(deps=repositories, conversation_id=uuid7())


async def invoke(tool, context, **arguments):
    return json.loads(await tool.execute(context, json.dumps(arguments)))


async def create_researcher(context):
    return await invoke(
        create_agent,
        context,
        name=" researcher ",
        instructions="Find primary sources",
        model="gpt-6.2-sol",
    )


async def test_agent_creation_normalizes_name_and_rejects_duplicates(run_context):
    assert await create_researcher(run_context) == {"name": "researcher"}
    with pytest.raises(ToolFailed, match="already exists"):
        await create_researcher(run_context)

    agents = await invoke(get_agents, run_context)
    assert [agent["name"] for agent in agents] == [ORCHESTRATOR, "researcher"]
    saved = await invoke(get_agent, run_context, name="researcher")
    assert saved["spec"] == {
        "instructions": "Find primary sources",
        "model": "gpt-6.2-sol",
        "tools": [],
    }


async def test_blank_agent_name_is_rejected(run_context):
    with pytest.raises(ToolFailed, match="Agent name is required"):
        await invoke(
            create_agent,
            run_context,
            name="  ",
            instructions="work",
            model="gpt-6.2-sol",
        )


async def test_update_preserves_or_clears_tools_explicitly(run_context):
    await create_researcher(run_context)
    tools = [
        {"name": "echo", "description": "Echo JSON", "parameters": {}, "cmd": ["echo"]}
    ]
    arguments = {
        "name": "researcher",
        "instructions": "Summarize",
        "model": "gpt-6-luna",
    }
    assert await invoke(
        update_agent, run_context, **arguments, tools_json=json.dumps(tools)
    ) == {"name": "researcher"}

    await invoke(update_agent, run_context, **arguments, tools_json=None)
    saved = await invoke(get_agent, run_context, name="researcher")
    assert saved["spec"] == {
        "instructions": "Summarize",
        "model": "gpt-6-luna",
        "tools": tools,
    }

    await invoke(update_agent, run_context, **arguments, tools_json="[]")
    assert (await invoke(get_agent, run_context, name="researcher"))["spec"][
        "tools"
    ] == []


@pytest.mark.parametrize(
    ("name", "tools_json", "error"),
    [
        ("researcher", "{", "Invalid agent tool list"),
        ("missing", None, "was not found"),
    ],
)
async def test_update_rejects_invalid_tool_lists_and_missing_agents(
    run_context, name, tools_json, error
):
    await create_researcher(run_context)
    with pytest.raises(ToolFailed, match=error):
        await invoke(
            update_agent,
            run_context,
            name=name,
            instructions="changed",
            model="gpt-6-luna",
            tools_json=tools_json,
        )
    saved = await invoke(get_agent, run_context, name="researcher")
    assert saved["spec"]["instructions"] == "Find primary sources"


async def test_execution_tool_queues_a_new_conversation_with_its_input(run_context):
    await create_researcher(run_context)
    queued = await invoke(
        execute_agent, run_context, name="researcher", parameters="Find a source"
    )
    result = await invoke(get_agent_execution, run_context, id=queued["execution_id"])
    assert result["state"] == AgentExecutionState.PENDING
    assert result["agent_name"] == "researcher"
    (execution,) = await run_context.deps.execution_repository.pending_executions(
        retry_before=datetime.now(UTC)
    )
    assert str(execution.id) == queued["execution_id"]
    assert execution.conversation_id != run_context.conversation_id
    messages = await run_context.deps.message_repository.find_by_execution_ids(
        execution.conversation_id, [execution.id]
    )
    assert [message.payload for message in messages] == [
        {"role": "user", "content": "Find a source"}
    ]


@pytest.mark.parametrize(
    ("name", "error"), [(ORCHESTRATOR, "Telegram starts"), ("missing", "was not found")]
)
async def test_execution_tool_rejects_unavailable_agents(run_context, name, error):
    with pytest.raises(ToolFailed, match=error):
        await invoke(execute_agent, run_context, name=name, parameters="work")
    assert not await run_context.deps.execution_repository.has_pending(name)


async def test_lookup_tools_report_missing_records(run_context):
    with pytest.raises(ToolFailed, match="Agent 'missing' was not found"):
        await invoke(get_agent, run_context, name="missing")
    with pytest.raises(ToolFailed, match="Agent execution .* was not found"):
        await invoke(get_agent_execution, run_context, id=str(uuid7()))
