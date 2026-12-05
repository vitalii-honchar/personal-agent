from dataclasses import dataclass
from uuid import UUID

from pydantic import TypeAdapter, ValidationError

from personal_agent.agent.agent import AgentModel
from personal_agent.agent.tool.tool import RunContext, ToolFailed, tool
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository
from personal_agent.domain.agent import (
    ORCHESTRATOR,
    Agent,
    AgentExecution,
    AgentSpec,
    DynamicToolSpec,
)
from personal_agent.domain.conversation import Conversation, ConversationType, Message

dynamic_tools_adapter = TypeAdapter(list[DynamicToolSpec])


@dataclass
class AgentDeps:
    agent_repository: AgentRepository
    execution_repository: AgentExecutionRepository
    conversation_repository: ConversationRepository
    message_repository: MessageRepository


@tool
async def get_agents(ctx: RunContext[AgentDeps]) -> list[Agent]:
    """List saved agents."""
    return await ctx.deps.agent_repository.find_all()


@tool
async def get_agent(ctx: RunContext[AgentDeps], name: str) -> Agent:
    """Get a saved agent's configuration.

    Args:
        name: Unique saved agent name.
    """
    agent = await ctx.deps.agent_repository.get(name)
    if agent is None:
        raise ToolFailed(f"Agent {name!r} was not found.")
    return agent


@tool
async def create_agent(
    ctx: RunContext[AgentDeps], name: str, instructions: str, model: AgentModel
) -> dict[str, str]:
    """Save an agent configuration for later execution.

    Args:
        name: Unique name the user can refer to.
        instructions: Instructions for the agent.
        model: Use Sol for general work, Astra for complex reasoning, Terra for visual work,
            or Luna for simple tasks.
    """
    name = name.strip()
    if not name:
        raise ToolFailed("Agent name is required.")
    agent = Agent(name=name, spec=AgentSpec(instructions=instructions, model=model))
    if not await ctx.deps.agent_repository.create(agent):
        raise ToolFailed(f"Agent {name!r} already exists.")
    return {"name": agent.name}


@tool
async def update_agent(
    ctx: RunContext[AgentDeps],
    name: str,
    instructions: str,
    model: AgentModel,
    tools_json: str | None,
) -> dict[str, str]:
    """Update an agent's instructions, model, and saved tools.

    Args:
        name: Unique saved agent name.
        instructions: New instructions for the agent.
        model: OpenAI model ID.
        tools_json: Complete JSON array of tool specs, each with name, description,
            parameters (strict JSON Schema object), and cmd (array of command arguments).
            Use null to preserve the saved tools, or "[]" to clear them.
    """
    try:
        tools = (
            dynamic_tools_adapter.validate_json(tools_json, extra="forbid")
            if tools_json is not None
            else None
        )
    except ValidationError as err:
        raise ToolFailed(f"Invalid agent tool list: {err}") from err

    if not await ctx.deps.agent_repository.update_configuration(
        name, instructions, model, tools=tools
    ):
        raise ToolFailed(f"Agent {name!r} was not found.")
    return {"name": name}


@tool
async def execute_agent(
    ctx: RunContext[AgentDeps], name: str, parameters: str
) -> dict[str, UUID]:
    """Queue an agent run in a separate conversation and return its execution ID.

    Args:
        name: Unique saved agent name.
        parameters: Self-contained task prompt with the context needed to complete it.
    """
    if name == ORCHESTRATOR:
        raise ToolFailed("Telegram starts orchestrator executions.")
    if await ctx.deps.agent_repository.get(name) is None:
        raise ToolFailed(f"Agent {name!r} was not found.")
    conversation = Conversation(conversation_type=ConversationType.AGENT)
    execution = AgentExecution(agent_name=name, conversation_id=conversation.id)
    message = Message(
        conversation_id=conversation.id,
        payload={"role": "user", "content": parameters},
    )
    await ctx.deps.conversation_repository.save(conversation)
    await ctx.deps.execution_repository.save(execution)
    await ctx.deps.message_repository.save_all(execution.id, [message])
    conversation.agent_execution_id = execution.id
    await ctx.deps.conversation_repository.save(conversation)
    return {"execution_id": execution.id}


@tool
async def get_agent_execution(ctx: RunContext[AgentDeps], id: UUID) -> AgentExecution:
    """Check a queued agent execution's state and read its result when complete.

    Args:
        id: Execution ID returned by execute_agent.
    """
    execution = await ctx.deps.execution_repository.get(id)
    if execution is None:
        raise ToolFailed(f"Agent execution {id} was not found.")
    return execution
