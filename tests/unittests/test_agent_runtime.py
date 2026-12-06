import json
from unittest.mock import AsyncMock
from uuid import uuid7

import pytest
from openai.types.responses import ParsedResponse

from personal_agent.agent.agent_factory import AgentFactory, TextReply
from personal_agent.agent.skills_registry import SkillsRegistry
from personal_agent.agent.tool.dynamic_tool import DynamicTool
from personal_agent.domain.agent import AgentSpec, DynamicToolSpec
from personal_agent.domain.conversation import Message


def tool_call(name, arguments, call_id):
    return {
        "type": "function_call",
        "name": name,
        "arguments": arguments,
        "call_id": call_id,
        "parsed_arguments": json.loads(arguments),
    }


def response_with_output(*items):
    return ParsedResponse[TextReply].model_construct(output=list(items))


@pytest.fixture
def model_client():
    return AsyncMock()


async def test_runtime_returns_tool_results_to_model_and_stores_replayable_messages(
    model_client, repositories, tmp_path, text_response
):
    calls = [
        tool_call("get_agents", "{}", "call_1"),
        tool_call("get_agent", '{"name":"missing"}', "call_2"),
        tool_call("unregistered", "{}", "call_3"),
    ]
    outputs = iter([response_with_output(*calls), text_response("Done")])
    requests = []

    async def parse(**request):
        requests.append({**request, "input": list(request["input"])})
        return next(outputs)

    model_client.responses.parse.side_effect = parse
    skill = tmp_path / "SKILL.md"
    skill.write_text(
        '---\nname: "sources & notes"\ndescription: "use <sources>"\n---\nDetails\n',
        encoding="utf-8",
    )
    runtime = AgentFactory(
        model_client, SkillsRegistry([tmp_path]), repositories
    ).create(AgentSpec("Research", "test-model"))
    conversation_id = uuid7()
    history = [
        Message(conversation_id, {"role": "user", "content": "Who is available?"})
    ]

    result = await runtime.execute(conversation_id, history)

    initial, followup = requests
    assert initial["input"] == [history[0].payload]
    assert initial["model"] == "test-model"
    assert initial["text_format"] is TextReply
    assert initial["store"] is False
    assert "sources &amp; notes" in initial["instructions"]
    assert "use &lt;sources&gt;" in initial["instructions"]
    assert {"type": "web_search"} in initial["tools"]
    assert all(
        tool["strict"] for tool in initial["tools"] if tool["type"] == "function"
    )
    assert followup["input"][1:] == [
        message.payload for message in result.messages[:-1]
    ]
    assert all("parsed_arguments" not in item for item in followup["input"][1:4])
    successful, failed, unsupported = followup["input"][-3:]
    assert successful["call_id"] == "call_1"
    assert json.loads(successful["output"])[0]["name"] == "orchestrator"
    assert failed == {
        "type": "function_call_output",
        "call_id": "call_2",
        "output": "Agent 'missing' was not found.",
    }
    assert unsupported["output"] == "Unsupported tool: unregistered"
    assert result.output == TextReply(text="Done")
    assert result.messages[-1].payload.get("content") == [
        {"type": "output_text", "text": '{"text": "Done"}', "annotations": []}
    ]
    assert all(
        message.conversation_id == conversation_id for message in result.messages
    )


async def test_runtime_limits_tool_rounds(model_client, repositories, tmp_path):
    model_client.responses.parse.return_value = response_with_output(
        tool_call("unregistered", "{}", "call_1")
    )
    runtime = AgentFactory(
        model_client, SkillsRegistry([tmp_path]), repositories
    ).create(AgentSpec("Research", "test-model"))
    runtime.max_recursion = 2

    with pytest.raises(RuntimeError, match="tool call limit"):
        await runtime.execute(uuid7(), [])

    assert model_client.responses.parse.await_count == 2


def test_factory_keeps_builtins_and_adds_distinct_dynamic_tools(
    model_client, repositories, tmp_path
):
    runtime = AgentFactory(
        model_client, SkillsRegistry([tmp_path]), repositories
    ).create(
        AgentSpec(
            "Research",
            "test-model",
            tools=[
                DynamicToolSpec("shell", "Duplicate", {}, ["echo"]),
                DynamicToolSpec("summarize", "Custom", {}, ["echo"]),
            ],
        )
    )
    tools = [tool for tool in runtime.tools if tool.spec.name in {"shell", "summarize"}]
    builtin, custom = tools
    assert builtin.spec.name == "shell"
    assert not isinstance(builtin, DynamicTool)
    assert isinstance(custom, DynamicTool)
    assert custom.spec.name == "summarize"
    assert custom.spec.cmd == ["echo"]
