
from aiogram import Bot, Dispatcher, F
from aiogram.types import Message
from personal_agent.domain import Message as DomainMessage
from personal_agent.db.message_repository import MessageRepository
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
import logging

logger = logging.getLogger(__name__)

dispatcher = Dispatcher()

@dispatcher.message(F.text.as_("text"))
async def chat(
    message: Message,
    text: str,
    orchestrator: Agent,
    message_repository: MessageRepository,
    telegram_allowed_chat_id: str
) -> None:
    chat_id = str(message.chat.id)
    logger.info("Handle message: chat_id = %s, message = %s", chat_id, text)
    if chat_id != telegram_allowed_chat_id:
        logger.warning("Access denied: chat_id = %s", chat_id)
        await message.answer("Access denied")
        return
    messages = await message_repository.find_by_conversation_id(chat_id)
    old_messages = [to_model_message(msg) for msg in messages]
    result = await orchestrator.run(text, message_history=old_messages)

    new_messages = [to_domain_message(chat_id, msg) for msg in result.new_messages()]

    for msg in new_messages:
        await message_repository.save(msg)

    await message.answer(result.output)


def to_model_message(message: DomainMessage) -> ModelMessage:
    return ModelMessagesTypeAdapter.validate_python([message.data])[0]


def to_domain_message(conversation_id: str, message: ModelMessage) -> DomainMessage:
    data = ModelMessagesTypeAdapter.dump_python([message], mode="json")[0]
    return DomainMessage(conversation_id=conversation_id, data=data)

async def run_telegram_bot(
    bot: Bot,
    message_repository: MessageRepository,
    orchestrator: Agent,
    telegram_allowed_chat_id: str
) -> None:
    async with bot.context() as bot:
        await dispatcher.start_polling(
            bot,
            close_bot_session=False,
            orchestrator=orchestrator,
            message_repository=message_repository,
            telegram_allowed_chat_id=telegram_allowed_chat_id
        )
