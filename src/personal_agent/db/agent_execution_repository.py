from personal_agent.domain.agent import AgentExecution


class AgentExecutionRepository:

    async def find_pending_executions(self, limit: int = 100) -> list[AgentExecution]:
        return []
