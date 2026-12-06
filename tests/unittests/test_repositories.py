from datetime import UTC, datetime, timedelta

from personal_agent.domain.agent import (
    ORCHESTRATOR,
    Agent,
    AgentExecution,
    AgentExecutionState,
    AgentSpec,
)
from personal_agent.domain.conversation import Message


async def test_active_conversations_are_reused_and_can_be_replaced(repositories):
    conversations = repositories.conversation_repository
    original = await conversations.get_or_create_active(100)
    other = await conversations.get_or_create_active(200)
    assert await conversations.get_or_create_active(100) == original

    replacement = await conversations.start_new(100)

    assert replacement.id != original.id
    assert await conversations.get_or_create_active(100) == replacement
    assert await conversations.get_or_create_active(200) == other
    assert await conversations.get_chat_id(original.id) == 100


async def test_pending_queue_prioritizes_first_attempts_and_keeps_agent_order(
    repositories,
):
    executions = repositories.execution_repository
    conversation = await repositories.conversation_repository.start_new(100)
    names = ("blocked", "older", "recent", "fresh")
    for name in names:
        await repositories.agent_repository.create(
            Agent(AgentSpec("work", "model"), name)
        )
    cutoff = datetime(2026, 1, 1, tzinfo=UTC)
    blocked = AgentExecution(
        "blocked", conversation.id, executed_at=cutoff + timedelta(seconds=1)
    )
    blocked_next = AgentExecution("blocked", conversation.id)
    older = AgentExecution(
        "older", conversation.id, executed_at=cutoff - timedelta(seconds=30)
    )
    recent = AgentExecution("recent", conversation.id, executed_at=cutoff)
    fresh = AgentExecution("fresh", conversation.id)
    for execution in (blocked, blocked_next, older, recent, fresh):
        await executions.save(execution)

    assert await executions.pending_executions(retry_before=cutoff) == [
        fresh,
        recent,
        older,
    ]
    assert await executions.pending_executions(retry_before=cutoff, limit=1) == [fresh]


async def test_history_includes_current_and_earlier_successful_runs(repositories):
    executions = repositories.execution_repository
    messages = repositories.message_repository
    conversation = await repositories.conversation_repository.start_new(100)
    other = await repositories.conversation_repository.start_new(200)
    completed = AgentExecution(
        ORCHESTRATOR, conversation.id, state=AgentExecutionState.COMPLETED
    )
    delivered_later = AgentExecution(
        ORCHESTRATOR, conversation.id, state=AgentExecutionState.EXECUTED
    )
    failed = AgentExecution(
        ORCHESTRATOR, conversation.id, state=AgentExecutionState.FAILED
    )
    current = AgentExecution(ORCHESTRATOR, conversation.id)
    later = AgentExecution(
        ORCHESTRATOR, conversation.id, state=AgentExecutionState.COMPLETED
    )
    unrelated = AgentExecution(
        ORCHESTRATOR, other.id, state=AgentExecutionState.COMPLETED
    )
    for execution in (completed, delivered_later, failed, unrelated, current, later):
        await executions.save(execution)

    older_message = Message(conversation.id, {"role": "user", "content": "previous"})
    current_message = Message(conversation.id, {"role": "user", "content": "now"})
    await messages.save_all(current.id, [current_message])
    await messages.save_all(completed.id, [older_message])

    history_ids = await executions.history_execution_ids(current)
    assert history_ids == [completed.id, delivered_later.id, current.id]
    assert await messages.find_by_execution_ids(conversation.id, history_ids) == [
        older_message,
        current_message,
    ]
