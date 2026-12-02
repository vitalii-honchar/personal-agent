import asyncio
from contextlib import suppress
from dataclasses import dataclass
from uuid import UUID, uuid7

from openai import AsyncOpenAI
from pydantic import BaseModel

from personal_agent.agent.agent import Agent, RunContext, ToolFailed, tool
from personal_agent.agent.common import shell
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.domain.agent import Agent as DomainAgent
from personal_agent.domain.agent import AgentModel, SubagentToolSpec
from personal_agent.domain.conversation import Message


class TextReply(BaseModel):
    text: str


@dataclass
class SubAgentDeps:
    agent_id: UUID
    agent_repository: AgentRepository


async def execute_subagent(
    client: AsyncOpenAI,
    subagent: DomainAgent,
    parameters: str,
    agent_repository: AgentRepository,
) -> TextReply:
    builtins = [get_subagent, update_subagent, shell]
    builtin_names = {tool.spec.name for tool in builtins}
    agent = Agent(
        client=client,
        model=subagent.data.model,
        instructions=subagent.data.instructions,
        tools=[
            *builtins,
            *(
                SubagentTool(spec)
                for spec in subagent.data.tools
                if spec.name not in builtin_names
            ),
        ],
        deps=SubAgentDeps(agent_id=subagent.id, agent_repository=agent_repository),
        output_type=TextReply,
    )
    conversation_id = uuid7()
    prompt = Message(
        conversation_id=conversation_id,
        payload={"role": "user", "content": parameters},
    )
    result = await agent.execute(conversation_id, [prompt])

    if result.output is None or not result.output.text:
        raise ToolFailed(f"Sub-agent {subagent.id} returned no reply text.")

    return result.output


@tool
async def get_subagent(ctx: RunContext[SubAgentDeps]) -> DomainAgent:
    """Read your own saved configuration."""
    agent_id = ctx.deps.agent_id
    subagent = await ctx.deps.agent_repository.get(agent_id)
    if subagent is None:
        raise ToolFailed(f"Sub-agent {agent_id} was not found.")
    return subagent


@tool
async def update_subagent(
    ctx: RunContext[SubAgentDeps], instructions: str, model: AgentModel
) -> dict[str, UUID]:
    """Update your own instructions and model for future runs.

    Args:
        instructions: New instructions.
        model: New OpenAI model ID.
    """
    agent_id = ctx.deps.agent_id
    updated = await ctx.deps.agent_repository.update_configuration(
        agent_id, instructions, model
    )
    if not updated:
        raise ToolFailed(f"Sub-agent {agent_id} was not found.")
    return {"sub_agent_id": agent_id}


@dataclass
class SubagentTool[DepsT]:
    spec: SubagentToolSpec

    async def execute(self, ctx: RunContext[DepsT], args: str) -> str:
        if not self.spec.cmd:
            raise ToolFailed(f"No command configured for {self.spec.name}.")

        try:
            process = await asyncio.create_subprocess_exec(
                *self.spec.cmd,
                args,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except (OSError, ValueError) as err:
            raise ToolFailed(f"Could not start {self.spec.name}: {err}") from err

        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()
            raise

        if process.returncode != 0:
            error = stderr.decode("utf-8", errors="replace").strip()
            raise ToolFailed(
                f"{self.spec.name} exited with code {process.returncode}: {error}"
            )
        return stdout.decode("utf-8", errors="replace")
