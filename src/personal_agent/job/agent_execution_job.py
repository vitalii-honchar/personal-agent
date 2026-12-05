import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from personal_agent.agent.agent_factory import AgentFactory
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.agent import (
    ORCHESTRATOR,
    AgentExecution,
    AgentExecutionState,
)

logger = logging.getLogger(__name__)


@dataclass
class AgentExecutionJob:
    execution_repository: AgentExecutionRepository
    agent_repository: AgentRepository
    message_repository: MessageRepository
    agent_factory: AgentFactory
    poll_interval: float = 1.0

    async def run(self) -> None:
        running_agents: set[str] = set()
        async with asyncio.TaskGroup() as tasks:
            while True:
                executions = await self.execution_repository.pending_executions(
                    exclude_agents=running_agents
                )
                for execution in executions:
                    if execution.agent_name in running_agents:
                        continue
                    running_agents.add(execution.agent_name)
                    tasks.create_task(self._run_execution(execution, running_agents))
                await asyncio.sleep(self.poll_interval)

    async def _run_execution(
        self, execution: AgentExecution, running_agents: set[str]
    ) -> None:
        try:
            if await self.message_repository.has_messages(execution.id):
                await self._execute(execution)
        except Exception:
            logger.exception("Agent execution %s will be retried", execution.id)
        finally:
            running_agents.remove(execution.agent_name)

    async def _execute(self, execution: AgentExecution) -> None:
        agent = await self.agent_repository.get(execution.agent_name)
        if agent is None:
            raise LookupError(f"Agent {execution.agent_name!r} was not found.")
        execution_ids = await self.execution_repository.history_execution_ids(execution)
        history = await self.message_repository.find_by_execution_ids(
            execution.conversation_id, execution_ids
        )
        runtime = self.agent_factory.create(agent.spec)
        if execution.executed_at is not None:
            execution.retries += 1
        execution.executed_at = datetime.now(UTC)
        await self.execution_repository.save(execution)

        result = await runtime.execute(execution.conversation_id, history)
        execution.state = (
            AgentExecutionState.EXECUTED
            if execution.agent_name == ORCHESTRATOR
            else AgentExecutionState.COMPLETED
        )
        execution.result = (
            result.output.model_dump(mode="json") if result.output else None
        )
        await self.message_repository.save_all(execution.id, result.messages)
        await self.execution_repository.save(execution)
