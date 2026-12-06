# Personal Agent

A research project for exploring how LLM agents use tools, load skills on
demand, and delegate work to other agents. The app runs in a single process
with a Telegram bot, a SQLite-backed execution queue, and a read-only web
inspector for conversations, tool calls, skills, and active runs.

## Architecture

![Agent runtime showing a trigger, a message loop, the LLM, the skills registry, and example tools](docs/ai-agent.png)

The runtime refreshes the skills catalog before each run. The model sees skill
names, descriptions, and paths, and can read a skill's `SKILL.md` on demand
through the shell tool. The agent sends conversation history to the OpenAI
Responses API and feeds tool results back into the model until it produces a
final response.

Telegram queues messages for the orchestrator in SQLite. An execution worker
runs the orchestrator and any delegated agents. A separate job delivers
orchestrator replies back to Telegram. The `execute_agent` tool returns an
execution ID that `get_agent_execution` uses to look up the delegated run.

## Run locally

Requires Python 3.15 or later and `uv`. Create a `.env` file in the repo root
with your OpenAI API key, Telegram bot token, and allowed Telegram chat ID.

```dotenv
OPENAI_API_KEY=your-openai-api-key
TELEGRAM_BOT_TOKEN=your-telegram-bot-token
TELEGRAM_ALLOWED_CHAT_ID=your-telegram-chat-id
```

```sh
uv run --env-file .env personal-agent
```

Send your bot a message or open the [local inspector](http://127.0.0.1:8000).

## Development

Run `make code-style` for type, lint, and format checks. Run
`uv run --locked pytest` for tests that use simulated OpenAI and Telegram calls.
