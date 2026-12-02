from dataclasses import dataclass
from uuid import UUID

from openai import AsyncOpenAI
from pydantic import BaseModel

from personal_agent.agent import subagent
from personal_agent.agent.common import shell
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.domain.agent import Agent as DomainAgent
from personal_agent.domain.agent import AgentModel, AgentSpec

from .agent import Agent, RunContext, ToolFailed, tool

ORCHESTRATOR_MODEL = "gpt-6.2-sol"
ORCHESTRATOR_INSTRUCTIONS = """You are a personal assistant who helps the user achieve their goals.
- Delegate tasks to suitable sub-agents when helpful.
- Create or update sub-agents when needed. Wait for a tool result before making another call that depends on it.
- Provide concise and well formatted answers which are easy to read"""


@dataclass
class OrchestratorDeps:
    agent_repository: AgentRepository
    client: AsyncOpenAI


class TextReply(BaseModel):
    text: str


def create_orchestrator_agent(
    client: AsyncOpenAI, agent_repository: AgentRepository
) -> Agent[OrchestratorDeps, TextReply]:
    return Agent(
        client=client,
        model=ORCHESTRATOR_MODEL,
        instructions=ORCHESTRATOR_INSTRUCTIONS,
        tools=[
            get_subagents,
            get_subagent,
            create_subagent,
            update_subagent,
            execute_subagent,
            shell,
        ],
        deps=OrchestratorDeps(agent_repository=agent_repository, client=client),
        output_type=TextReply,
    )


async def _load_subagent(repository: AgentRepository, id: UUID) -> DomainAgent:
    subagent = await repository.get(id)
    if subagent is None:
        raise ToolFailed(f"Sub-agent {id} was not found.")
    return subagent


@tool
async def get_subagents(ctx: RunContext[OrchestratorDeps]) -> list[DomainAgent]:
    """List available sub-agents."""
    return await ctx.deps.agent_repository.find_all()


@tool
async def get_subagent(ctx: RunContext[OrchestratorDeps], id: UUID) -> DomainAgent:
    """Get a sub-agent's configuration.

    Args:
        id: Sub-agent ID.
    """
    return await _load_subagent(ctx.deps.agent_repository, id)


@tool
async def create_subagent(
    ctx: RunContext[OrchestratorDeps], instructions: str, model: AgentModel
) -> dict[str, UUID]:
    """Create a sub-agent.

    Args:
        instructions: Instructions for the sub-agent.
        model: Use Sol for general work, Astra for complex reasoning, Terra for visual work,
            or Luna for simple tasks.
    """
    subagent = DomainAgent(
        data=AgentSpec(instructions=instructions, model=model, tools=[])
    )
    await ctx.deps.agent_repository.save(subagent)
    return {"sub_agent_id": subagent.id}


@tool
async def update_subagent(
    ctx: RunContext[OrchestratorDeps],
    id: UUID,
    instructions: str,
    model: AgentModel,
) -> dict[str, UUID]:
    """Update an existing sub-agent's instructions and model.

    Args:
        id: Sub-agent ID.
        instructions: New instructions for the sub-agent.
        model: OpenAI model ID.
    """
    if not await ctx.deps.agent_repository.update_configuration(
        id, instructions, model
    ):
        raise ToolFailed(f"Sub-agent {id} was not found.")
    return {"sub_agent_id": id}


@tool
async def execute_subagent(
    ctx: RunContext[OrchestratorDeps], id: UUID, parameters: str
) -> str:
    """Run a sub-agent on a self-contained task and return its reply.

    Args:
        id: Sub-agent ID.
        parameters: Task prompt with the context needed to complete it.
    """
    result = await subagent.execute_subagent(
        client=ctx.deps.client,
        subagent=await _load_subagent(ctx.deps.agent_repository, id),
        parameters=parameters,
        agent_repository=ctx.deps.agent_repository,
    )
    return result.text
