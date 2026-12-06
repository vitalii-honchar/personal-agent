import json
import sys
from uuid import uuid7

import pytest
from pydantic import BaseModel

from personal_agent.agent.tool.dynamic_tool import DynamicTool
from personal_agent.agent.tool.shell_tool import shell
from personal_agent.agent.tool.tool import RunContext, ToolFailed, tool
from personal_agent.domain.agent import DynamicToolSpec


@pytest.fixture
def context():
    return RunContext(deps="notes", conversation_id=uuid7())


async def test_shell_returns_output_and_nonzero_status(context):
    command = "printf report; printf diagnostic >&2; exit 3"
    result = json.loads(await shell.execute(context, json.dumps({"command": command})))
    assert result == {"stdout": "report", "stderr": "diagnostic", "exit_code": 3}


async def test_dynamic_tool_passes_json_as_one_argument(context):
    command = [sys.executable, "-c", "import sys; print(sys.argv[1])"]
    tool = DynamicTool(DynamicToolSpec("echo", "Echo arguments", {}, command))
    arguments = '{"name": "a value with spaces"}'
    assert await tool.execute(context, arguments) == arguments + "\n"


@pytest.mark.parametrize(
    ("command", "error"),
    [
        ([], "No command configured"),
        (["\x00"], "Could not start"),
        (
            [sys.executable, "-c", "import sys; sys.exit('invalid document')"],
            "exited with code 1: invalid document",
        ),
    ],
)
async def test_dynamic_tool_reports_execution_failure(context, command, error):
    tool = DynamicTool(DynamicToolSpec("read", "Read a document", {}, command))
    with pytest.raises(ToolFailed, match=error):
        await tool.execute(context, "{}")


class Document(BaseModel):
    title: str


async def test_function_tool_validates_input_and_passes_typed_arguments(context):
    @tool
    def title(ctx: RunContext[str], doc: Document) -> str:
        """Read a title.

        Args:
            doc: Source document.
        """
        return f"{ctx.deps}: {doc.title}"

    assert title.spec.parameters["additionalProperties"] is False
    assert title.spec.parameters["required"] == ["doc"]
    assert (
        json.loads(await title.execute(context, '{"doc":{"title":"Ada"}}'))
        == "notes: Ada"
    )
    with pytest.raises(ToolFailed, match="Invalid arguments for title"):
        await title.execute(context, '{"doc":{"title":"Ada"},"extra":true}')


def test_function_tool_rejects_unsupported_signatures():
    def positional(value: str, /):
        pass

    def missing_annotation(value):
        pass

    def optional(value: str = "default"):
        pass

    for function, error in (
        (positional, "must accept a keyword"),
        (missing_annotation, "needs a type annotation"),
        (optional, "must be required"),
    ):
        with pytest.raises(TypeError, match=error):
            tool(function)
