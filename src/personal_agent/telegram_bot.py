import logging
from collections.abc import Iterable, Iterator
from html import escape

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.methods import SendRichMessage
from aiogram.types import BotCommand, InputRichMessage, Message

from personal_agent.agent.running_agents import RunningAgents
from personal_agent.agent.skills_registry import SkillsRegistry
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

RICH_MESSAGE_BYTE_BUDGET = 32768
# Each entry uses at most four blocks. Leave room for the heading and list.
RICH_MESSAGE_ENTRIES_PER_PAGE = 100
RICH_TEXT_SEGMENT_LENGTH = 4096
NEW_COMMAND = BotCommand(command="new", description="Start a new conversation")
AGENTS_COMMAND = BotCommand(command="agents", description="List all saved agents")
RUNNING_AGENTS_COMMAND = BotCommand(
    command="running_agents", description="Show active agent executions"
)
SKILLS_COMMAND = BotCommand(command="skills", description="List available skills")

dispatcher = Dispatcher()


async def _answer_rich(message: Message, html: str) -> None:
    await SendRichMessage(
        chat_id=message.chat.id,
        rich_message=InputRichMessage(html=html),
        business_connection_id=message.business_connection_id,
        message_thread_id=message.message_thread_id
        if message.is_topic_message
        else None,
        direct_messages_topic_id=(
            message.direct_messages_topic.topic_id
            if message.direct_messages_topic
            else None
        ),
    ).as_(message.bot)


def _escaped_text_segments(text: str) -> Iterator[str]:
    for offset in range(0, max(1, len(text)), RICH_TEXT_SEGMENT_LENGTH):
        yield escape(text[offset : offset + RICH_TEXT_SEGMENT_LENGTH], quote=False)


async def _answer_rich_entries(
    message: Message, title: str, entries: Iterable[str], *, bullet_list: bool = False
) -> None:
    header = f"<h2>{title}</h2>" + ("<ul>" if bullet_list else "")
    footer = "</ul>" if bullet_list else ""
    overhead = len((header + footer).encode())
    page: list[str] = []
    size = overhead
    for entry in entries:
        entry_size = len(entry.encode())
        if page and (
            size + entry_size > RICH_MESSAGE_BYTE_BUDGET
            or len(page) == RICH_MESSAGE_ENTRIES_PER_PAGE
        ):
            await _answer_rich(message, header + "".join(page) + footer)
            page.clear()
            size = overhead
        page.append(entry)
        size += entry_size

    if page:
        await _answer_rich(message, header + "".join(page) + footer)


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
    await _answer_rich(message, "<p>✅ <b>Started a new conversation.</b></p>")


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
        await _answer_rich(message, "<h2>Saved agents</h2><p>No agents are saved.</p>")
        return

    entries = (
        f"<li>{name}</li>"
        for agent in agents
        for name in _escaped_text_segments(agent.name)
    )
    await _answer_rich_entries(
        message, f"Saved agents ({len(agents)})", entries, bullet_list=True
    )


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
        await _answer_rich(
            message, "<h2>Running agents</h2><p>No agents are currently running.</p>"
        )
        return

    def entries() -> Iterator[str]:
        for agent in agents:
            name_segments = _escaped_text_segments(agent.name)
            heading = f"<h3>{next(name_segments)}</h3>"
            for segment in name_segments:
                yield heading
                heading = f"<p>{segment}</p>"
            retries = "retry" if agent.retries == 1 else "retries"
            yield (
                f'{heading}<p>Started <tg-time unix="{int(agent.started_at.timestamp())}" '
                f'format="dT">{agent.started_at:%Y-%m-%d %H:%M:%S %Z}</tg-time>'
                f" · {agent.retries} {retries}</p>"
                "<details><summary>Execution ID</summary>"
                f"<p><code>{agent.execution_id}</code></p></details>"
            )

    await _answer_rich_entries(message, f"Running agents ({len(agents)})", entries())


@dispatcher.message(Command(SKILLS_COMMAND.command))
async def show_skills(
    message: Message,
    skills_registry: SkillsRegistry,
    telegram_allowed_chat_id: str,
) -> None:
    if not await _is_allowed(message, telegram_allowed_chat_id):
        return
    await skills_registry.reload()
    skills = skills_registry.skills_catalogue
    if not skills:
        await _answer_rich(
            message, "<h2>Skills catalogue</h2><p>No skills are available.</p>"
        )
        return

    def entries() -> Iterator[str]:
        for skill in skills:
            for name in _escaped_text_segments(skill.name):
                yield f"<h3>{name}</h3>"
            for description in _escaped_text_segments(skill.description):
                yield f"<p>{description}</p>"

    await _answer_rich_entries(message, f"Skills catalogue ({len(skills)})", entries())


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
    skills_registry: SkillsRegistry,
    telegram_allowed_chat_id: str,
) -> None:
    await bot.set_my_commands(
        [NEW_COMMAND, AGENTS_COMMAND, RUNNING_AGENTS_COMMAND, SKILLS_COMMAND]
    )
    await dispatcher.start_polling(
        bot,
        close_bot_session=False,
        handle_as_tasks=False,
        agent_repository=agent_repository,
        conversation_repository=conversation_repository,
        execution_repository=execution_repository,
        message_repository=message_repository,
        running_agents=running_agents,
        skills_registry=skills_registry,
        telegram_allowed_chat_id=telegram_allowed_chat_id,
    )
