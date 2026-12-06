import pytest
from openai.types.responses import ResponseOutputMessage

from personal_agent.agent.agent_factory import TextReply

from .chat import EvalChat

pytestmark = pytest.mark.eval


async def test_orchestrator_recalls_a_code_from_history(orchestrator: EvalChat) -> None:
    code = "COBALT-731"
    remember = f"Remember the code {code} for this conversation. Acknowledge briefly."
    recall = "What code did I ask you to remember? Reply with only the code."

    first_turn = await orchestrator.send_message(remember)
    acknowledgement = (await orchestrator.wait_for_response(first_turn)).strip()
    assert acknowledgement
    last_turn = await orchestrator.send_message(recall)
    assert (await orchestrator.wait_for_response(last_turn)).strip() == code

    history = [message.payload for message in await orchestrator.history(last_turn)]
    assert [message.get("role") for message in history if "role" in message] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert [
        message.get("content") for message in history if message.get("role") == "user"
    ] == [remember, recall]
    assert [
        TextReply.model_validate_json(part.text).text.strip()
        for message in history
        if message.get("role") == "assistant"
        for part in ResponseOutputMessage.model_validate(message).content
        if part.type == "output_text"
    ] == [acknowledgement, code]
