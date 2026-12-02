import logging
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from openai import AsyncOpenAI

from personal_agent.db.agent_repository import AgentRepository
from personal_agent.domain.agent import Agent as DomainAgent

from .agent import Agent, RunContext, ToolFailed, tool

logger = logging.getLogger(__name__)

ORCHESTRATOR_INSTRUCTIONS = """You are personal assistent who should help user achieve his goals.
- You work as a manager who orchestrates user requests and delegates them to the right executor.
- Create and execute sub-agents to delegate request processing."""


@dataclass
class OrchestratorDeps:
    agent_repository: AgentRepository


def create_orchestrator_agent(
    client: AsyncOpenAI, agent_repository: AgentRepository
) -> Agent:
    return Agent(
        client=client,
        instructions=ORCHESTRATOR_INSTRUCTIONS,
        tools=[get_subagents],
        deps=OrchestratorDeps(
            agent_repository=agent_repository,
        ),
    )


@tool
async def get_subagents(ctx: RunContext[OrchestratorDeps]) -> list[DomainAgent]:
    """Get available Sub-Agents.

    Args:
        ctx: The context.

    Returns:
        List of Sub-Agents.
    """
    return await ctx.deps.agent_repository.find_all()


@tool
async def get_subagent(ctx: RunContext[OrchestratorDeps], id: UUID) -> DomainAgent:
    """Get Sub-Agent by id.

    Args:
        ctx: The context.
        id: Sub-Agent id.

    Returns:
        Sub-Agent spec.
    """
    sub_agent = await ctx.deps.agent_repository.get(id)
    if sub_agent is None:
        raise ToolFailed(f"Sub-agent {id} was not found.")

    return sub_agent


# @tool
# async def create_subagent(
#     ctx: RunContext[OrchestratorDeps],
#     system_prompt: str,
#     model: Literal["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"],
# ) -> dict[str, UUID]:
#     """Create Sub-Agent
#
#     Args:
#         ctx: The context.
#         system_prompt: Sub-Agent system prompt.
#         model: OpenAI model ID. Use Sol for general work, Astra for complex reasoning,
#             Terra for visual work, or Luna for simple, focused tasks.
#
#     Returns:
#         Id of created Sub-Agent.
#     """
#     sub_agent_spec = AgentSpec(
#         model=f"openai:{model}",
#         instructions=(system_prompt),
#         retries=3,
#     )
#     sub_agent = DomainAgent(data=sub_agent_spec.model_dump())
#     await ctx.deps.agent_repository.save(sub_agent)
#     return {"sub_agent_id": sub_agent.id}


# @tool
# async def update_subagent(
#     ctx: RunContext[OrchestratorDeps],
#     id: UUID,
#     system_prompt: str,
#     model: Literal["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"],
# ) -> dict[str, UUID]:
#     """Update Sub-Agent
#
#     Args:
#         ctx: The context.
#         id: Id of Sub-Agent to update.
#         system_prompt: Sub-Agent system prompt.
#         model: OpenAI model ID. Use Sol for general work, Astra for complex reasoning,
#             Terra for visual work, or Luna for simple, focused tasks.
#
#     Returns:
#         Id of updated Sub-Agent.
#     """
#     sub_agent = await ctx.deps.agent_repository.get(id)
#     if sub_agent is None:
#         raise ToolFailed(f"Sub-agent {id} was not found.")
#
#     sub_agent_spec = AgentSpec(
#         model=f"openai:{model}",
#         instructions=(system_prompt),
#         retries=3,
#     )
#     sub_agent.data = sub_agent_spec.model_dump()
#     await ctx.deps.agent_repository.save(sub_agent)
#     return {"sub_agent_id": sub_agent.id}


# @tool
# async def execute_agent(
#     ctx: RunContext[OrchestratorDeps], id: UUID, parameters: str
# ) -> str:
#     """Execute Sub-Agent
#
#     Args:
#         ctx: The context.
#         id: Id of Sub-Agent to execute.
#         parameters: Prompt which contains parameters for Sub-Agent.
#
#     Returns:
#         Prompt with Sub-Agent execution result.
#     """
#     logger.info("Execute agent: id = %s, parameters = %s", id, parameters)
#
#     sub_agent = await ctx.deps.agent_repository.get(id)
#     if sub_agent is None:
#         raise ToolFailed(f"Sub-agent {id} was not found.")
#
#     agent = Agent.from_spec(
#         AgentSpec.model_validate(sub_agent.data),
#         capabilities=[LocalWorkspace("."), Shell()],
#     )
#     result = await agent.run(parameters)
#     return result.output
