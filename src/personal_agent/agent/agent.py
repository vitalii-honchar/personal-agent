import asyncio
import logging
from dataclasses import dataclass
from inspect import Parameter, iscoroutinefunction, signature
from typing import Any, Callable, Protocol, get_type_hints
from uuid import UUID

from docstring_parser import parse
from openai import AsyncOpenAI
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputItem
from openai.types.responses.response_input_param import FunctionCallOutput
from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic_core import to_json

from personal_agent.domain.conversation import Message

logger = logging.getLogger(__name__)


class ToolParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class RunContext[DepsT]:
    deps: DepsT
    conversation_id: UUID


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: type[ToolParameters]


class Tool[DepsT](Protocol):
    spec: ToolSpec

    async def execute(self, ctx: RunContext[DepsT], args: str) -> str: ...


@dataclass
class FunctionTool[DepsT]:
    spec: ToolSpec
    function: Callable[..., Any]

    async def execute(self, ctx: RunContext[DepsT], args: str) -> str:
        model = self.spec.parameters
        validated = model.model_validate_json(args)
        # Keep validated Python objects intact rather than dumping nested models.
        kwargs = {name: getattr(validated, name) for name in model.model_fields}
        kwargs["ctx"] = ctx

        if iscoroutinefunction(self.function):
            result = await self.function(**kwargs)
        else:
            result = await asyncio.to_thread(self.function, **kwargs)

        return to_json(result).decode("utf-8")


def tool(fn: Callable[..., Any]) -> FunctionTool:
    doc = parse(fn.__doc__ or "")
    descriptions = {p.arg_name: p.description for p in doc.params}
    hints = get_type_hints(fn, include_extras=True)
    fields: dict[str, Any] = {}

    for name, param in signature(fn).parameters.items():
        if param.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
            raise TypeError(f"{fn.__name__}: {name} must accept a keyword argument")
        if name not in hints:
            raise TypeError(f"{fn.__name__}: {name} needs a type annotation")
        if param.default is not Parameter.empty:
            raise TypeError(f"{fn.__name__}: {name} must be required for strict tools")

        fields[name] = (hints[name], Field(description=descriptions.get(name)))

    parameters = create_model(f"{fn.__name__}Args", __base__=ToolParameters, **fields)
    return FunctionTool(
        spec=ToolSpec(fn.__name__, doc.short_description or "", parameters),
        function=fn,
    )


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


class ToolFailed(Exception):
    pass


@dataclass
class Agent[DepsT]:
    client: AsyncOpenAI
    tools: list[Tool]
    instructions: str
    deps: DepsT

    async def execute(
        self, conversation_id: UUID, history: list[Message]
    ) -> list[Message]:
        logger.info(
            "Starting agent run conversation_id=%s history_count=%d",
            conversation_id,
            len(history),
        )
        new_outputs = []
        input = [msg.payload for msg in history]
        context = RunContext(conversation_id=conversation_id, deps=self.deps)
        while True:
            response = await self.client.responses.create(
                instructions=self.instructions,
                input=input,  # pyright: ignore[reportArgumentType]
            )
            logger.info(
                "Received model response conversation_id=%s response_id=%s output_count=%d",
                conversation_id,
                response.id,
                len(response.output),
            )
            new_outputs += response.output
            input += response.output

            tool_results = await self.execute_tools(context, response.output)
            if len(tool_results) == 0:
                break

            logger.info(
                "Completed tool calls conversation_id=%s response_id=%s tool_count=%d",
                conversation_id,
                response.id,
                len(tool_results),
            )
            for tool_result in tool_results:
                result = tool_result.to_openai()
                input.append(result)
                new_outputs.append(result)

        messages = [
            Message(conversation_id=conversation_id, payload=output)
            for output in new_outputs
        ]
        logger.info(
            "Finished agent run conversation_id=%s output_count=%d",
            conversation_id,
            len(messages),
        )
        return messages

    async def execute_tools(
        self, context: RunContext[DepsT], output: list[ResponseOutputItem]
    ) -> list[ToolResult]:
        tool_executions: list[asyncio.Task[ToolResult]] = []
        for item in output:
            if item.type == "function_call":
                tool_executions.append(
                    asyncio.create_task(self.execute_tool(context, item))
                )

        if len(tool_executions) == 0:
            return []

        return await asyncio.gather(*tool_executions)

    async def execute_tool(
        self, context: RunContext[DepsT], call: ResponseFunctionToolCall
    ) -> ToolResult:
        for tool in self.tools:
            if tool.spec.name == call.name:
                try:
                    result = await tool.execute(context, call.arguments)
                    return ToolResult(call_id=call.call_id, output=result)
                except ToolFailed as err:
                    return ToolResult(call_id=call.call_id, output=str(err))
        raise Exception("unsupported tool")
