from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from personal_agent.db.agent_repository import AgentRepository
from pydantic_ai import Agent, AgentRetries, AgentSpec, RunContext
from pydantic_ai.capabilities import Caching
from pydantic_ai.exceptions import ToolFailed
from personal_agent.domain import Agent as DomainAgent

@dataclass
class OrchestratorDeps:
    agent_repository: AgentRepository

orchestrator_agent = Agent(
    "openai:gpt-6.2-sol",
    output_type=str,
    instructions=(
        '''You are personal assistent who should help user achieve his goals.
- You work as a manager who orchestrates user requests and delegates them to the right executor.
- Create and execute sub-agents to delegate request processing.'''
    ),
    deps_type=OrchestratorDeps,
    retries=AgentRetries(tools=3, output=3),
    capabilities=[Caching()]
)

@orchestrator_agent.tool
async def get_subagents(ctx: RunContext[OrchestratorDeps]) -> list[DomainAgent]:
    """Get available Sub-Agents.

    Args:
        ctx: The context.
    """
    return await ctx.deps.agent_repository.find_all()

@orchestrator_agent.tool(strict=True)
async def create_subagent(
    ctx: RunContext[OrchestratorDeps],
    system_prompt: str,
    model: Literal["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"],
) -> dict[str, UUID]:
    """Create Sub-Agent

    Args:
        ctx: The context.
        system_prompt: Sub-Agent system prompt.
        model: OpenAI model ID. Use Sol for general work, Astra for complex reasoning,
            Terra for visual work, or Luna for simple, focused tasks.
    """
    sub_agent_spec = AgentSpec(
        model=f"openai:{model}",
        instructions=(system_prompt),
        retries=3,
    )
    sub_agent = DomainAgent(data=sub_agent_spec.model_dump())
    await ctx.deps.agent_repository.save(sub_agent)
    return {"sub_agent_id": sub_agent.id}


@orchestrator_agent.tool(strict=True)
async def update_subagent(
    ctx: RunContext[OrchestratorDeps],
    id: UUID,
    system_prompt: str,
    model: Literal["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"],
) -> dict[str, UUID]:
    """Update Sub-Agent

    Args:
        ctx: The context.
        id: Id of Sub-Agent to update.
        system_prompt: Sub-Agent system prompt.
        model: OpenAI model ID. Use Sol for general work, Astra for complex reasoning,
            Terra for visual work, or Luna for simple, focused tasks.
    """
    sub_agent = await ctx.deps.agent_repository.get(id)
    if sub_agent is None:
        raise ToolFailed(f"Sub-agent {id} was not found.")

    sub_agent_spec = AgentSpec(
        model=f"openai:{model}",
        instructions=(system_prompt),
        retries=3,
    )
    sub_agent.data = sub_agent_spec.model_dump()
    await ctx.deps.agent_repository.save(sub_agent)
    return {"sub_agent_id": sub_agent.id}
