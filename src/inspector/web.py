from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, Query, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from personal_agent.agent.running_agents import RunningAgents
from personal_agent.agent.skills_registry import SkillsRegistry
from personal_agent.db.agent_execution_repository import AgentExecutionRepository
from personal_agent.db.agent_repository import AgentRepository
from personal_agent.db.conversation_repository import ConversationRepository
from personal_agent.db.message_repository import MessageRepository

PAGE_SIZE = 30
Page = Annotated[int, Query(ge=1, le=1_000_000_000)]

_directory = Path(__file__).parent
_templates = Jinja2Templates(directory=_directory / "templates")


def create_inspector(
    conversations: ConversationRepository,
    executions: AgentExecutionRepository,
    messages: MessageRepository,
    skills_registry: SkillsRegistry,
    running_agents: RunningAgents,
    *,
    agents: AgentRepository,
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/static", StaticFiles(directory=_directory / "static"), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def conversation_index(request: Request, page: Page = 1) -> HTMLResponse:
        rows = await conversations.find_page(
            offset=(page - 1) * PAGE_SIZE, limit=PAGE_SIZE + 1
        )
        return _render(
            request,
            "conversations.html",
            conversations=rows[:PAGE_SIZE],
            page=page,
            has_next=len(rows) > PAGE_SIZE,
        )

    @app.get("/conversations/{conversation_id}", response_class=HTMLResponse)
    async def conversation_detail(
        request: Request, conversation_id: UUID, page: Page = 1
    ) -> HTMLResponse:
        conversation = await conversations.get(conversation_id)
        if conversation is None:
            return _render(request, "missing-conversation.html", status_code=404)
        rows = await executions.find_by_conversation(
            conversation_id, offset=(page - 1) * PAGE_SIZE, limit=PAGE_SIZE + 1
        )
        page_executions = rows[:PAGE_SIZE]
        history = await messages.find_grouped_by_execution_ids(
            conversation_id, [execution.id for execution in page_executions]
        )
        return _render(
            request,
            "conversation.html",
            conversation=conversation,
            executions=page_executions,
            history=history,
            page=page,
            has_next=len(rows) > PAGE_SIZE,
        )

    @app.get("/skills", response_class=HTMLResponse)
    async def skills_index(request: Request) -> HTMLResponse:
        return _render(
            request,
            "skills.html",
            skills=sorted(
                skills_registry.skills.values(), key=lambda skill: skill.spec.name
            ),
        )

    @app.get("/agents", response_class=HTMLResponse)
    async def agent_index(request: Request) -> HTMLResponse:
        return _render(request, "agents.html", agents=await agents.find_all())

    @app.get("/running-agents", response_class=HTMLResponse)
    async def running_agent_index(request: Request) -> HTMLResponse:
        return _render(
            request, "running-agents.html", agents=await running_agents.snapshot()
        )

    @app.get("/running-agents/activity", response_class=HTMLResponse)
    async def running_agent_activity(request: Request) -> HTMLResponse:
        return _render(
            request, "agent-activity.html", agents=await running_agents.snapshot()
        )

    return app


def _render(
    request: Request, template: str, *, status_code: int = 200, **context: object
) -> HTMLResponse:
    return _templates.TemplateResponse(
        request,
        template,
        context,
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )
