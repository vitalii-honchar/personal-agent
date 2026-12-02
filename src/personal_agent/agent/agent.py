import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from openai import AsyncOpenAI, OpenAI
from openai.types.responses import ResponseInputItemParam, ResponseOutputItem

from personal_agent.agent.tool_executor import ToolExecutor, ToolParams, ToolResult
from personal_agent.domain.conversation import Message

logger = logging.getLogger(__name__)


@dataclass
class Agent:
    client: AsyncOpenAI
    tool_executor: ToolExecutor
    instructions: str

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

            tool_results = await self.execute_tools(response.output)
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

    async def execute_tools(self, output: list[ResponseOutputItem]) -> list[ToolResult]:
        tool_executions: list[asyncio.Task[ToolResult]] = []
        for item in output:
            if item.type == "function_call":
                tool_executions.append(
                    asyncio.create_task(
                        self.tool_executor.execute(
                            ToolParams(
                                name=item.name,
                                args=item.arguments,
                                call_id=item.call_id,
                            )
                        )
                    )
                )

        if len(tool_executions) == 0:
            return []

        return await asyncio.gather(*tool_executions)
