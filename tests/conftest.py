import json

import pytest
from openai.types.responses import ParsedResponse

from personal_agent.agent.agent_factory import TextReply, seed_orchestrator
from personal_agent.agent.tool.agent_tools import AgentDeps
from personal_agent.db import init_db
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository


@pytest.fixture
async def repositories(tmp_path):
    async with init_db(tmp_path / "test.sqlite3") as engine:
        repositories = AgentDeps(
            AgentRepository(engine),
            AgentExecutionRepository(engine),
            ConversationRepository(engine),
            MessageRepository(engine),
        )
        await seed_orchestrator(repositories.agent_repository)
        yield repositories


@pytest.fixture
def text_response():
    def make_response(text):
        return ParsedResponse[TextReply].model_construct(
            output=[
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps({"text": text}),
                            "annotations": [],
                            "parsed": TextReply(text=text),
                        }
                    ],
                }
            ]
        )

    return make_response
