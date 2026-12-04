import logging

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import InputRichMessage, Message

from personal_agent.agent.agent import Agent
from personal_agent.agent.orchestrator_agent import OrchestratorDeps, TextReply
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.conversation import Message as DomainMessage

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
    orchestrator: Agent[OrchestratorDeps, TextReply],
    message_repository: MessageRepository,
    conversation_repository: ConversationRepository,
    telegram_allowed_chat_id: str,
) -> None:
    chat_id = str(message.chat.id)
    if not await _is_allowed(message, telegram_allowed_chat_id):
        return
    conversation = await conversation_repository.get_or_create_active()
    history = await message_repository.find_by_conversation_id(conversation.id)
    user_message = DomainMessage(
        conversation_id=conversation.id, payload={"role": "user", "content": text}
    )
    result = await orchestrator.execute(conversation.id, [*history, user_message])
    await message_repository.save_all([user_message, *result.messages])
    if result.output and result.output.text:
        await message.answer_rich(InputRichMessage(markdown=result.output.text))
    else:
        logger.warning("Agent returned no reply text for chat_id=%s", chat_id)
        await message.answer("I couldn't generate a reply.")


async def run_telegram_bot(
    bot: Bot,
    message_repository: MessageRepository,
    conversation_repository: ConversationRepository,
    orchestrator: Agent[OrchestratorDeps, TextReply],
    telegram_allowed_chat_id: str,
) -> None:
    async with bot.context() as bot:
        await dispatcher.start_polling(
            bot,
            close_bot_session=False,
            handle_as_tasks=False,
            orchestrator=orchestrator,
            message_repository=message_repository,
            conversation_repository=conversation_repository,
            telegram_allowed_chat_id=telegram_allowed_chat_id,
        )
