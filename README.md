# Personal Agent

Run the Telegram bot, both background jobs, and the web inspector with
`uv run --env-file .env personal-agent`.

Open [Agent Inspector](http://127.0.0.1:8000) to browse Telegram and delegated
conversations, inspect stored messages and tool payloads, read loaded skills, and
watch running agents. The running-agent view refreshes every three seconds.
The inspector is read-only and serves from localhost without authentication.
Set `INSPECTOR_PORT` in `.env` to change the port.

`src/app` shares a SQLite database and the in-memory registries between the
Telegram runtime in `src/personal_agent` and the FastAPI and htmx views in
`src/inspector`.

Startup applies the SQLite schema and upserts the agent named `orchestrator`.
The base migration requires a fresh SQLite database.

Telegram creates a pending execution, saves the input message, and updates the
conversation's latest execution ID before acknowledging the request. If the
orchestrator already has pending work, the acknowledgement says the message is queued.
The execution job polls up to 20 agents' oldest eligible runs and starts at most one
per poll. First attempts come before retries, which are ordered by most recent attempt.
Different agents can run concurrently. Each agent runs one execution at a time in queue order. A failed
run stays pending and can retry one minute after its last attempt started. Each attempt
records its start time, and every attempt after the first increments the retry count.
Regular agents complete in the worker. Orchestrator results remain `EXECUTED` until the Telegram delivery job
sends the reply to the conversation's chat ID and marks the execution `COMPLETED`.
Unsent replies are available after a restart. If Telegram accepts a reply and the
process stops before saving completion, the next delivery attempt can send it again.

At startup the bot replaces its default Telegram command menu with `/new`,
`/agents`, `/running_agents`, and `/skills`. Use `/new` to start a conversation,
`/agents` to list saved agents, `/running_agents` to see active executions, and
`/skills` to list available skills by name.

The skills registry scans `~/.agents/skills` and `.agents/skills` by default.
Set `SKILLS_DIRS` in `.env` to a JSON list to add directories after the defaults.
When two skills share a name, the one from the later directory takes precedence.

```dotenv
SKILLS_DIRS='["~/.codex/skills", "test-runtime/skills"]'
```

Use `execute_agent` with a saved agent name to queue a delegated run.
Use `get_agent_execution` with the returned execution ID to read its status and result.

## Code style

Run `make code-style` from the repository root to type-check `src` and `tests`
with Pyright and check linting and formatting with Ruff. Pyright and VS Code's
Pylance use the shared `[tool.pyright]` configuration in `pyproject.toml`.

## Tests

Run `uv run --locked pytest` from the repository root. The tests in
`tests/unittests` use temporary SQLite databases and simulated OpenAI and Telegram
calls, so they run without API credentials. Pytest reports missing lines and
branches across `src`, including migrations, and fails below
80.01% combined coverage.

Run the live orchestrator eval with `uv run --locked pytest -m eval --no-cov`.
It uses `OPENAI_API_KEY` from the environment or `.env`, runs the agent executor
against a temporary SQLite database, and checks the persisted history of a
two-turn conversation.
