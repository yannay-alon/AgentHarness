from collections.abc import Sequence

from langchain.agents.middleware import AgentMiddleware, TodoListMiddleware
from langchain_core.messages import BaseMessage, HumanMessage

from src.stages.base import BaseStage, OutputT
from src.stages.clarification.prompt import format_clarifications
from src.stages.planning.prompt import PLANNING_SYSTEM_PROMPT
from src.stages.planning.plan import Plan
from src.research_models.research_state import ResearchContext, ResearchState


class PlannerBuilder(BaseStage[Plan]):
    def format_messages(
        self, input_data: ResearchState, context: ResearchContext
    ) -> list[BaseMessage]:
        messages = [HumanMessage(content=input_data.input.research_question)]

        if input_data.clarification_questions and input_data.clarification_answers:
            formatted_clarifications = format_clarifications(
                input_data.clarification_questions, input_data.clarification_answers
            )
            messages.extend(formatted_clarifications)

        return messages

    def _get_response_format(self) -> type[Plan]:
        return Plan

    def _build_system_prompt(self) -> str:
        return PLANNING_SYSTEM_PROMPT.format()

    def _build_middlewares(self) -> Sequence[AgentMiddleware]:
        return []
