from dataclasses import dataclass
from uuid import UUID

from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.agent import ORCHESTRATOR, AgentExecution
from personal_agent.domain.conversation import Conversation, Message


@dataclass
class AgentService:
    conversation_repository: ConversationRepository
    execution_repository: AgentExecutionRepository
    message_repository: MessageRepository

    async def queue_orchestrator_message(
        self, conversation: Conversation, text: str
    ) -> tuple[UUID, bool]:
        has_pending_work = await self.execution_repository.has_pending(ORCHESTRATOR)
        execution = AgentExecution(
            agent_name=ORCHESTRATOR, conversation_id=conversation.id
        )
        user_message = Message(
            conversation_id=conversation.id, payload={"role": "user", "content": text}
        )
        await self.execution_repository.save(execution)
        await self.message_repository.save_all(execution.id, [user_message])
        conversation.agent_execution_id = execution.id
        await self.conversation_repository.save(conversation)
        return execution.id, has_pending_work
