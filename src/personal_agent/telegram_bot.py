import logging

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import BotCommand, Message

from personal_agent.agent.running_agents import RunningAgents
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.agent import (
    ORCHESTRATOR,
    AgentExecution,
)
from personal_agent.domain.conversation import Message as DomainMessage

logger = logging.getLogger(__name__)

TELEGRAM_MESSAGE_LIMIT = 4096
NEW_COMMAND = BotCommand(command="new", description="Start a new conversation")
AGENTS_COMMAND = BotCommand(command="agents", description="List all saved agents")
RUNNING_AGENTS_COMMAND = BotCommand(
    command="running_agents", description="Show active agent executions"
)

dispatcher = Dispatcher()


async def _is_allowed(message: Message, allowed_chat_id: str) -> bool:
    chat_id = str(message.chat.id)
    if chat_id == allowed_chat_id:
        return True
    logger.warning("Access denied: chat_id = %s", chat_id)
    await message.answer("Access denied")
    return False


@dispatcher.message(Command(NEW_COMMAND.command))
async def new_conversation(
    message: Message,
    conversation_repository: ConversationRepository,
    telegram_allowed_chat_id: str,
) -> None:
    if not await _is_allowed(message, telegram_allowed_chat_id):
        return
    await conversation_repository.start_new(message.chat.id)
    await message.answer("Started a new conversation.")


@dispatcher.message(Command(AGENTS_COMMAND.command))
async def show_agents(
    message: Message,
    agent_repository: AgentRepository,
    telegram_allowed_chat_id: str,
) -> None:
    if not await _is_allowed(message, telegram_allowed_chat_id):
        return
    agents = await agent_repository.find_all()
    if not agents:
        await message.answer("No agents are saved.")
        return

    names = "\n".join(agent.name for agent in agents)
    while len(names) > TELEGRAM_MESSAGE_LIMIT:
        split_at = names.rfind("\n", 1, TELEGRAM_MESSAGE_LIMIT + 1)
        if split_at == -1:
            split_at = TELEGRAM_MESSAGE_LIMIT
        await message.answer(names[:split_at])
        names = names[split_at:].removeprefix("\n")
    await message.answer(names)


@dispatcher.message(Command(RUNNING_AGENTS_COMMAND.command))
async def show_running_agents(
    message: Message,
    running_agents: RunningAgents,
    telegram_allowed_chat_id: str,
) -> None:
    if not await _is_allowed(message, telegram_allowed_chat_id):
        return
    agents = await running_agents.snapshot()
    if not agents:
        await message.answer("No agents are currently running.")
        return
    entries = [
        f"{agent.name}\n"
        f"Started: {agent.started_at:%Y-%m-%d %H:%M:%S %Z}\n"
        f"Retries: {agent.retries}\n"
        f"Execution ID: {agent.execution_id}"
        for agent in agents
    ]
    await message.answer("\n\n".join(entries))


@dispatcher.message(F.text.as_("text"))
async def chat(
    message: Message,
    text: str,
    conversation_repository: ConversationRepository,
    execution_repository: AgentExecutionRepository,
    message_repository: MessageRepository,
    telegram_allowed_chat_id: str,
) -> None:
    if not await _is_allowed(message, telegram_allowed_chat_id):
        return
    conversation = await conversation_repository.get_or_create_active(message.chat.id)
    user_message = DomainMessage(
        conversation_id=conversation.id, payload={"role": "user", "content": text}
    )
    has_pending_work = await execution_repository.has_pending(ORCHESTRATOR)
    execution = AgentExecution(agent_name=ORCHESTRATOR, conversation_id=conversation.id)
    await execution_repository.save(execution)
    await message_repository.save_all(execution.id, [user_message])
    conversation.agent_execution_id = execution.id
    await conversation_repository.save(conversation)
    if has_pending_work:
        await message.answer(
            "⏳ Your message is queued and will be processed after the current work."
        )
    else:
        await message.answer("⏳ Agent is working.")


async def run_telegram_bot(
    bot: Bot,
    agent_repository: AgentRepository,
    conversation_repository: ConversationRepository,
    execution_repository: AgentExecutionRepository,
    message_repository: MessageRepository,
    running_agents: RunningAgents,
    telegram_allowed_chat_id: str,
) -> None:
    await bot.set_my_commands([NEW_COMMAND, AGENTS_COMMAND, RUNNING_AGENTS_COMMAND])
    await dispatcher.start_polling(
        bot,
        close_bot_session=False,
        handle_as_tasks=False,
        agent_repository=agent_repository,
        conversation_repository=conversation_repository,
        execution_repository=execution_repository,
        message_repository=message_repository,
        running_agents=running_agents,
        telegram_allowed_chat_id=telegram_allowed_chat_id,
    )
