
from uuid import UUID

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import InputRichMessage, Message
from personal_agent.agent.orchestrator_agent import OrchestratorDeps
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.domain import Message as DomainMessage
from personal_agent.db.message_repository import MessageRepository
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
import logging

logger = logging.getLogger(__name__)

dispatcher = Dispatcher()


async def _is_allowed(message: Message, allowed_chat_id: str) -> bool:
    chat_id = str(message.chat.id)
    if chat_id == allowed_chat_id:
        return True
    logger.warning("Access denied: chat_id = %s", chat_id)
    await message.answer("Access denied")
    return False


@dispatcher.message(Command("new"))
async def new_conversation(
    message: Message,
    conversation_repository: ConversationRepository,
    telegram_allowed_chat_id: str,
) -> None:
    if not await _is_allowed(message, telegram_allowed_chat_id):
        return
    await conversation_repository.start_new()
    await message.answer("Started a new conversation.")


@dispatcher.message(F.text.as_("text"))
async def chat(
    message: Message,
    text: str,
    orchestrator: Agent,
    message_repository: MessageRepository,
    conversation_repository: ConversationRepository,
    agent_repository: AgentRepository,
    telegram_allowed_chat_id: str
) -> None:
    chat_id = str(message.chat.id)
    logger.info("Handle message: chat_id = %s, message = %s", chat_id, text)
    if not await _is_allowed(message, telegram_allowed_chat_id):
        return
    conversation = await conversation_repository.get_or_create_active()
    messages = await message_repository.find_by_conversation_id(conversation.id)
    old_messages = [to_model_message(msg) for msg in messages]
    result = await orchestrator.run(
        text,
        message_history=old_messages,
        deps=OrchestratorDeps(agent_repository)
    )

    new_messages = [
        to_domain_message(conversation.id, msg) for msg in result.new_messages()
    ]

    for msg in new_messages:
        await message_repository.save(msg)

    logger.info("Response: chat_id = %s, output = %s", chat_id, result.output)
    await message.answer_rich(InputRichMessage(markdown=result.output))


def to_model_message(message: DomainMessage) -> ModelMessage:
    return ModelMessagesTypeAdapter.validate_python([message.data])[0]


def to_domain_message(conversation_id: UUID, message: ModelMessage) -> DomainMessage:
    data = ModelMessagesTypeAdapter.dump_python([message], mode="json")[0]
    return DomainMessage(conversation_id=conversation_id, data=data)

async def run_telegram_bot(
    bot: Bot,
    message_repository: MessageRepository,
    conversation_repository: ConversationRepository,
    agent_repository: AgentRepository,
    orchestrator: Agent[OrchestratorDeps],
    telegram_allowed_chat_id: str
) -> None:
    async with bot.context() as bot:
        await dispatcher.start_polling(
            bot,
            close_bot_session=False,
            orchestrator=orchestrator,
            message_repository=message_repository,
            conversation_repository=conversation_repository,
            agent_repository=agent_repository,
            telegram_allowed_chat_id=telegram_allowed_chat_id
        )
