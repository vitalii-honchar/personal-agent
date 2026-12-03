import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass

from personal_agent.agent.tool.tool import RunContext, ToolFailed, ToolSpec

logger = logging.getLogger(__name__)


@dataclass
class SubagentToolSpec(ToolSpec):
    cmd: list[str]


@dataclass
class SubagentTool[DepsT]:
    spec: SubagentToolSpec

    async def execute(self, ctx: RunContext[DepsT], args: str) -> str:
        logger.info(
            "Subagent tool input tool=%s conversation_id=%s args=%r",
            self.spec.name,
            ctx.conversation_id,
            args,
        )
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
            logger.warning(
                "Subagent tool failed to start tool=%s conversation_id=%s error=%r",
                self.spec.name,
                ctx.conversation_id,
                err,
            )
            raise ToolFailed(f"Could not start {self.spec.name}: {err}") from err

        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()
            raise

        output = stdout.decode("utf-8", errors="replace")
        error = stderr.decode("utf-8", errors="replace")
        logger.info(
            "Subagent tool output tool=%s conversation_id=%s exit_code=%s stdout=%r stderr=%r",
            self.spec.name,
            ctx.conversation_id,
            process.returncode,
            output,
            error,
        )
        if process.returncode != 0:
            raise ToolFailed(
                f"{self.spec.name} exited with code {process.returncode}: {error.strip()}"
            )
        return output
