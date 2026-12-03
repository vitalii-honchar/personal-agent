import asyncio
import os
import signal
from contextlib import suppress

from personal_agent.agent.tool.tool import ToolFailed, tool


@tool
async def shell(command: str) -> dict[str, str | int]:
    """Run a non-interactive shell command and return its output and exit code.

    Args:
        command: The command to run, including any shell syntax such as pipes.
    """
    try:
        process = await asyncio.create_subprocess_shell(
            command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=os.name == "posix",
        )
    except (OSError, ValueError) as err:
        raise ToolFailed(f"Could not start shell: {err}") from err

    try:
        stdout, stderr = await process.communicate()
    except asyncio.CancelledError:
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        await process.communicate()
        raise

    assert process.returncode is not None
    return {
        "stdout": stdout.decode("utf-8", errors="replace"),
        "stderr": stderr.decode("utf-8", errors="replace"),
        "exit_code": process.returncode,
    }
