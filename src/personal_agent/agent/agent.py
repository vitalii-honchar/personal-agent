import asyncio
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from inspect import Parameter, iscoroutinefunction, signature
from typing import Any, Callable, Concatenate, Protocol, cast, get_type_hints
from uuid import UUID

from docstring_parser import parse
from openai import AsyncOpenAI, pydantic_function_tool
from openai.types.responses import (
    FunctionToolParam,
    ParsedResponse,
    ResponseFunctionToolCall,
    ResponseInputItemParam,
)
from openai.types.responses.response_create_params import (
    ResponseCreateParamsNonStreaming,
)
from openai.types.responses.response_input_param import FunctionCallOutput
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
)

from personal_agent.domain.conversation import Message

logger = logging.getLogger(__name__)
json_adapter = TypeAdapter(Any)


def _strict_json_schema(model: type[BaseModel]) -> dict[str, object]:
    schema = pydantic_function_tool(model)["function"].get("parameters")
    if schema is None:
        raise RuntimeError(
            f"OpenAI SDK did not generate a JSON schema for {model.__name__}"
        )
    return schema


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

    def to_openai(self) -> FunctionToolParam:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": _strict_json_schema(self.parameters),
            "strict": True,
        }


class Tool[DepsT](Protocol):
    spec: ToolSpec

    async def execute(self, ctx: RunContext[DepsT], args: str) -> str: ...


@dataclass
class FunctionTool[DepsT]:
    spec: ToolSpec
    function: Callable[..., Any]

    async def execute(self, ctx: RunContext[DepsT], args: str) -> str:
        model = self.spec.parameters
        try:
            validated = model.model_validate_json(args)
        except ValidationError as err:
            raise ToolFailed(f"Invalid arguments for {self.spec.name}: {err}") from err
        # Keep validated Python objects intact rather than dumping nested models.
        kwargs = {name: getattr(validated, name) for name in model.model_fields}

        if iscoroutinefunction(self.function):
            result = await self.function(ctx=ctx, **kwargs)
        else:
            result = await asyncio.to_thread(self.function, ctx=ctx, **kwargs)

        return json_adapter.dump_json(result).decode("utf-8")


def tool[DepsT, **Params](
    fn: Callable[Concatenate[RunContext[DepsT], Params], Any],
) -> FunctionTool[DepsT]:
    doc = parse(fn.__doc__ or "")
    descriptions = {p.arg_name: p.description for p in doc.params}
    hints = get_type_hints(fn, include_extras=True)
    fields: dict[str, Any] = {}

    for name, param in signature(fn).parameters.items():
        if param.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
            raise TypeError(f"{fn.__name__}: {name} must accept a keyword argument")
        if name == "ctx":
            continue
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


@dataclass(frozen=True)
class AgentResult[OutputT: BaseModel]:
    messages: list[Message]
    output: OutputT | None


@dataclass
class Agent[DepsT, OutputT: BaseModel]:
    client: AsyncOpenAI
    model: str
    tools: list[Tool[DepsT]]
    instructions: str
    deps: DepsT
    output_type: type[OutputT]
    max_recursion: int = 1000

    async def execute(
        self, conversation_id: UUID, history: list[Message]
    ) -> AgentResult[OutputT]:
        logger.info(
            "Starting agent run conversation_id=%s history_count=%d",
            conversation_id,
            len(history),
        )
        new_outputs: list[ResponseInputItemParam] = []
        inputs = [msg.payload for msg in history]
        context = RunContext(conversation_id=conversation_id, deps=self.deps)
        for _ in range(self.max_recursion):
            response = await self.client.responses.parse(
                model=self.model, 
                instructions=self.instructions,
                input=inputs,
                tools=[tool.spec.to_openai() for tool in self.tools],
                text_format=self.output_type,
                store=False
            )
      
            # Keep SDK parsing metadata out of the items we replay to the API.
            items = [
                cast(
                    ResponseInputItemParam,
                    item.model_dump(
                        mode="json",
                        by_alias=True,
                        exclude_unset=True,
                        exclude={
                            "parsed_arguments": True,
                            "content": {"__all__": {"parsed"}},
                        },
                    ),
                )
                for item in response.output
            ]
            new_outputs.extend(items)
            inputs.extend(items)

            calls = [item for item in response.output if item.type == "function_call"]
            tool_results = await self.execute_tools(context, calls)
            if len(tool_results) == 0:
                output = response.output_parsed
                break

            for tool_result in tool_results:
                result = tool_result.to_openai()
                inputs.append(result)
                new_outputs.append(result)
        else:
            raise RuntimeError("The agent reached its tool call limit.")

        messages = [
            Message(conversation_id=conversation_id, payload=item)
            for item in new_outputs
        ]
        return AgentResult(messages=messages, output=output)

   
    async def execute_tools(
        self, context: RunContext[DepsT], calls: Iterable[ResponseFunctionToolCall]
    ) -> list[ToolResult]:
        return await asyncio.gather(
            *(self.execute_tool(context, call) for call in calls)
        )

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
        return ToolResult(call_id=call.call_id, output=f"Unsupported tool: {call.name}")
