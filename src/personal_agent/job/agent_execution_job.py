import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from personal_agent.agent.agent_factory import AgentFactory
from personal_agent.agent.running_agents import RunningAgent, RunningAgents
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.agent import (
    ORCHESTRATOR,
    AgentExecution,
    AgentExecutionState,
)

logger = logging.getLogger(__name__)
RETRY_DELAY = timedelta(minutes=1)


@dataclass
class AgentExecutionJob:
    execution_repository: AgentExecutionRepository
    agent_repository: AgentRepository
    message_repository: MessageRepository
    agent_factory: AgentFactory
    running_agents: RunningAgents
    poll_interval: float = 1.0

    async def run(self) -> None:
        async with asyncio.TaskGroup() as tasks:
            while True:
                executions = await self.execution_repository.pending_executions(
                    retry_before=datetime.now(UTC) - RETRY_DELAY
                )
                for execution in executions:
                    if await self.running_agents.try_start(execution.agent_name):
                        tasks.create_task(self._run_execution(execution))
                        break
                await asyncio.sleep(self.poll_interval)

    async def _run_execution(self, execution: AgentExecution) -> None:
        try:
            # The execution may have finished or retried during the poll.
            current = await self.execution_repository.get(execution.id)
            if (
                current is not None
                and current.state == AgentExecutionState.PENDING
                and current.executed_at == execution.executed_at
            ):
                await self._execute(current)
        except Exception:
            logger.exception("Agent execution %s will be retried", execution.id)
        finally:
            await self.running_agents.finish(execution.agent_name)

    async def _execute(self, execution: AgentExecution) -> None:
        agent = await self.agent_repository.get(execution.agent_name)
        if agent is None:
            raise LookupError(f"Agent {execution.agent_name!r} was not found.")
        execution_ids = await self.execution_repository.history_execution_ids(execution)
        history = await self.message_repository.find_by_execution_ids(
            execution.conversation_id, execution_ids
        )
        runtime = self.agent_factory.create(
            agent.spec, web_search=agent.name == ORCHESTRATOR
        )
        if execution.executed_at is not None:
            execution.retries += 1
        started_at = datetime.now(UTC)
        execution.executed_at = started_at
        await self.execution_repository.save(execution)
        await self.running_agents.record_start(
            RunningAgent(
                execution.agent_name, execution.id, started_at, execution.retries
            )
        )

        logger.info(
            "Starting agent execution agent_name=%s execution_id=%s retries=%d",
            execution.agent_name,
            execution.id,
            execution.retries,
        )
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
