import asyncio
from threading import Thread
from dataclasses import dataclass

from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from asyncio import sleep

from personal_agent.domain.agent import AgentExecution
from personal_agent.domain.conversation import Message

@dataclass
class AgentExecutionJob:
    message_repository: MessageRepository
    agent_repository: AgentRepository
    agent_execution_repository: AgentExecutionRepository
    conversation_repository: ConversationRepository

    async def run(self):
        while True:
            executions = await self.agent_execution_repository.find_pending_executions()
            tasks = [asyncio.create_task(self._execute(execution)) for execution in executions]
            await asyncio.gather(*tasks)
            await sleep(1)

    async def _execute(self, execution: AgentExecution):
        messages = await self.message_repository.find_by_conversation_id(execution.conversation_id)
        agent = await self.agent_repository.get(execution.agent_id)
        