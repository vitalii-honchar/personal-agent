import asyncio
import os
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from openai import AsyncOpenAI, OpenAI
from openai.types.responses import ResponseOutputItem

from personal_agent.domain.conversation import Message


class ToolExecutor(Protocol):
    async def execute(
        self, name: str, args: str, call_id: str
    ) -> tuple[str, str]: ...


@dataclass
class Agent:
    client: AsyncOpenAI
    tool_executor: ToolExecutor
    instructions: str

    async def execute(
        self, conversation_id: UUID, history: list[Message]
    ) -> list[Message]:
        result = []
        while True:
            input = [msg.payload for msg in history]
            response = await self.client.responses.create(
                instructions=self.instructions, input=input
            )
            result += response.output

            tools_to_execute = []
            for item in response.output:
                if item.type == "function_call":
                    item.arguments
                    tools_to_execute.append(item)

            if len(tools_to_execute) == 0:
                break

            tool_executions = [
                self.tool_executor.execute(tool.name, tool.arguments)
                for tool in tools_to_execute
            ]

        return [Message(conversation_id=conversation_id, payload=res) for res in result]

    async def execute_tools(self, output: list[ResponseOutputItem]) -> bool:
        tool_executions: list[asyncio.Task[tuple[str, str]]] = []
        for item in output:
            if item.type == "function_call":
                tool_executions.append(
                    asyncio.create_task(
                        self.tool_executor.execute(
                            item.name, item.arguments, item.call_id
                        )
                    )
                )

        if len(tool_executions) == 0:
            return False

        tool_results = await asyncio.gather(*tool_executions)
