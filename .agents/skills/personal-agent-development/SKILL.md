---
name: personal-agent-development
description: Develop and verify this research project's Python agent runtime, SQLite repositories, background jobs, Telegram bot, and built-in tools.
---

# Personal Agent Development

## Research scope

This is a research project designed to run in one process. Keep the implementation simple and defer distributed coordination, cross-repository atomicity, and other production hardening until the user asks for them.

## Architecture

- `src/personal_agent/domain/` defines dataclasses and execution states. Agent names are unique. `ORCHESTRATOR` is the reserved name used to seed and route the Telegram agent. Built-in agent tools accept saved names and return execution IDs for queued work.
- `src/personal_agent/personal_agent.py` wires the async SQLite repositories, the runtime factory, Telegram polling, and both jobs. The factory builds a runtime from the persisted spec. Use `DomainAgent` where the runtime and persisted classes named `Agent` share a module.
- Telegram creates a `PENDING` execution, saves the input and conversation pointer, then acknowledges the request. Each Telegram conversation stores its chat ID. A reply is routed through the execution's original conversation, including after `/new`.
- One `AgentExecutionJob` polls up to 20 agents' oldest eligible pending executions and launches at most one per poll. It prioritizes first attempts, then retries by most recent attempt. It uses the shared `RunningAgents` registry under an asyncio lock to skip busy agents and expose started attempts through Telegram's `/running_agents` command. Different agents can run concurrently. Keep this coordination local to the process. Record `executed_at` when an attempt starts and increment `retries` on each subsequent attempt. An execution stays pending after an error and retries indefinitely, with at least one minute between attempt starts. Save output messages before saving the execution result. Regular agents finish as `COMPLETED`. The orchestrator uses `EXECUTED` to queue a reply, including a fallback when a successful run returns no text.
- One `TelegramUpdateJob` sends `EXECUTED` orchestrator replies and saves `COMPLETED` after Telegram accepts the send. A failed send leaves the execution eligible for retry.

## Conventions and verification

- Each repository reads and writes exactly one table. Keep joins and cross-table subqueries out of repositories. Fetch related data with separate queries through the repositories that own the tables. For Telegram delivery, read finished executions, then look up each conversation's chat ID.
- Jobs, Telegram handlers, and agent tools call repositories directly. Each repository commits its own writes. Keep database engine and connection handling inside the database layer.
- Keep the SQLAlchemy table definitions and Alembic migrations aligned. Recreate the local research database when the user requests a schema reset.
- Run `make code-style` before committing and fix all reported issues as required by `AGENTS.md`. Run `uv run --locked pytest` to verify behavior.
