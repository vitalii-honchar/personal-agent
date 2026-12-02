from dataclasses import dataclass
from typing import Protocol

from openai.types.responses.response_input_param import FunctionCallOutput


@dataclass
class ToolResult:
    call_id: str
    output: str

    def to_openai(self) -> FunctionCallOutput:
        return {
            "type": "function_call_output",
            "call_id": self.call_id,
            "output": self.output,
        }


@dataclass
class ToolParams:
    name: str
    args: str
    call_id: str


class Tool(Protocol):
    name: str

    async def execute(self, args: str) -> str: ...


@dataclass
class ToolExecutor:
    tools: list[Tool]

    async def execute(self, params: ToolParams) -> ToolResult:
        for tool in self.tools:
            if tool.name == params.name:
                result = await tool.execute(params.args)
                return ToolResult(call_id=params.call_id, output=result)
        raise Exception("unsupported tool")
