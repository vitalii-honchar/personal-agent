from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

orchestrator_agent = Agent(
    "openai:gpt-6.2-sol",
    output_type=str,
    instructions=(
        'You are helpful personal agent who should help user achieve his goals'
    ),
)
