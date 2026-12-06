import asyncio
from dataclasses import dataclass
from uuid import UUID

from personal_agent.agent.agent_factory import TextReply
from personal_agent.agent.agent_service import AgentService
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.agent import AgentExecution, AgentExecutionState
from personal_agent.domain.conversation import Conversation, Message


@dataclass
class EvalChat:
    conversation: Conversation
    agent_service: AgentService
    executions: AgentExecutionRepository
    messages: MessageRepository

    async def send_message(self, text: str) -> UUID:
        execution_id, _ = await self.agent_service.queue_orchestrator_message(
            self.conversation, text
        )
        return execution_id

    async def wait_for_response(
        self, execution_id: UUID, *, timeout: float = 45
    ) -> str:
        try:
            async with asyncio.timeout(timeout):
                while True:
                    execution = await self._execution(execution_id)
                    if execution.state == AgentExecutionState.EXECUTED:
                        if execution.result is None:
                            raise AssertionError(
                                f"Execution {execution_id} returned no reply"
                            )
                        return TextReply.model_validate(execution.result).text
                    await asyncio.sleep(0.1)
        except TimeoutError:
            raise TimeoutError(
                f"Execution {execution_id} did not produce a reply within {timeout}s"
            ) from None

    async def history(self, execution_id: UUID) -> list[Message]:
        execution = await self._execution(execution_id)
        execution_ids = await self.executions.history_execution_ids(execution)
        return await self.messages.find_by_execution_ids(
            execution.conversation_id, execution_ids
        )

    async def _execution(self, execution_id: UUID) -> AgentExecution:
        execution = await self.executions.get(execution_id)
        if execution is None:
            raise LookupError(f"Execution {execution_id} was not found")
        return execution
