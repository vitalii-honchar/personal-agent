import asyncio
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, cast
from uuid import UUID
from xml.sax.saxutils import escape

from openai import AsyncOpenAI
from openai.types.responses import (
    FunctionToolParam,
    ParsedResponse,
    ResponseFunctionToolCall,
    ResponseInputItemParam,
    ToolParam,
)
from pydantic import BaseModel

from personal_agent.agent.skills_registry import SkillsRegistry
from personal_agent.agent.tool.tool import (
    RunContext,
    Tool,
    ToolFailed,
    ToolResult,
)
from personal_agent.domain.agent import ToolSpec
from personal_agent.domain.conversation import Message

logger = logging.getLogger(__name__)

type AgentModel = Literal["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"]


def _function_tool_param(spec: ToolSpec) -> FunctionToolParam:
    return {
        "type": "function",
        "name": spec.name,
        "description": spec.description,
        "parameters": spec.parameters,
        "strict": True,
    }


@dataclass(frozen=True)
class AgentResult[OutputT: BaseModel]:
    messages: list[Message]
    output: OutputT | None


@dataclass
class Agent[DepsT, OutputT: BaseModel]:
    client: AsyncOpenAI
    model: str
    tools: list[Tool[DepsT]]
    skills_registry: SkillsRegistry
    instructions: str
    deps: DepsT
    output_type: type[OutputT]
    max_recursion: int = 1000
    web_search: bool = False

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

        await self.skills_registry.reload()

        request_tools: list[ToolParam] = [
            _function_tool_param(tool.spec) for tool in self.tools
        ]
        if self.web_search:
            request_tools.append({"type": "web_search"})

        for _ in range(self.max_recursion):
            response = await self.client.responses.parse(
                model=self.model,
                instructions=self._create_instructions(),
                input=inputs,
                tools=request_tools,
                text_format=self.output_type,
                store=False,
            )
            items = self._get_output(response)

            new_outputs.extend(items)
            inputs.extend(items)

            calls = [item for item in response.output if item.type == "function_call"]
            tool_results = await self._execute_tools(context, calls)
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

    async def _execute_tools(
        self, context: RunContext[DepsT], calls: Iterable[ResponseFunctionToolCall]
    ) -> list[ToolResult]:
        return await asyncio.gather(
            *(self._execute_tool(context, call) for call in calls)
        )

    def _create_instructions(self) -> str:
        skills = self.skills_registry.skills_catalogue
        if not skills:
            return self.instructions

        skill_entries = "\n".join(
            f"  <skill>\n"
            f"    <name>{escape(skill.name)}</name>\n"
            f"    <description>{escape(skill.description)}</description>\n"
            f"    <location>{escape(str(skill.location))}</location>\n"
            f"  </skill>"
            for skill in skills
        )
        return (
            f"{self.instructions}\n\n"
            "The catalogue below lists skills you can load for specific tasks. "
            "When the user requests a skill or the task matches its description, "
            "use the shell tool to read the full SKILL.md at its listed location "
            "before proceeding. Quote the path in the shell command. "
            "Follow the loaded instructions and resolve any relative resource paths "
            "from the directory containing SKILL.md. Read those resources as needed.\n\n"
            f"<available_skills>\n{skill_entries}\n</available_skills>"
        )

    async def _execute_tool(
        self, context: RunContext[DepsT], call: ResponseFunctionToolCall
    ) -> ToolResult:
        logger.info(
            "Trying to execute a tool: tool = %s, args = %s", call.name, call.arguments
        )
        for tool in self.tools:
            if tool.spec.name == call.name:
                try:
                    logger.info(
                        "Execute tool: tool = %s, args = %s",
                        tool.spec.name,
                        call.arguments,
                    )
                    result = await tool.execute(context, call.arguments)
                    return ToolResult(call_id=call.call_id, output=result)
                except ToolFailed as err:
                    return ToolResult(call_id=call.call_id, output=str(err))
        return ToolResult(call_id=call.call_id, output=f"Unsupported tool: {call.name}")

    def _get_output(
        self, response: ParsedResponse[OutputT]
    ) -> list[ResponseInputItemParam]:
        return [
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
