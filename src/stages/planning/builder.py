from abc import ABC, abstractmethod
from collections.abc import Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import BaseMessage, HumanMessage

from src.stages.base import BaseStage
from src.stages.clarification.prompt import format_clarifications
from src.stages.planning.prompt import (
    PLANNING_SYSTEM_PROMPT,
    REPLANNING_SYSTEM_PROMPT,
)
from src.stages.planning.plan import Plan
from src.research_models.research_state import ResearchContext, ResearchState


class BasePlanBuilder(BaseStage[Plan], ABC):
    def _get_response_format(self) -> type[Plan]:
        return Plan

    def _build_middlewares(self) -> Sequence[AgentMiddleware]:
        return []

    @abstractmethod
    def _build_stage_messages(
        self, input_data: ResearchState, context: ResearchContext
    ) -> list[BaseMessage]:
        pass

    def format_messages(
        self, input_data: ResearchState, context: ResearchContext
    ) -> list[BaseMessage]:
        messages: list[BaseMessage] = [
            HumanMessage(content=f"Research Question: {input_data.input.research_question}")
        ]
        stage_messages = self._build_stage_messages(input_data, context)
        messages.extend(stage_messages)
        return messages


class PlannerBuilder(BasePlanBuilder):
    def _build_stage_messages(
        self, input_data: ResearchState, context: ResearchContext
    ) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        if (
            input_data.clarification_questions.questions
            and input_data.clarification_answers.answers
        ):
            formatted_clarifications = format_clarifications(
                input_data.clarification_questions, input_data.clarification_answers
            )
            messages.extend(formatted_clarifications)

        return messages

    def _build_system_prompt(self) -> str:
        return PLANNING_SYSTEM_PROMPT.format()


class RePlannerBuilder(BasePlanBuilder):
    def _build_system_prompt(self) -> str:
        return REPLANNING_SYSTEM_PROMPT.format()

    def _build_stage_messages(
        self, input_data: ResearchState, context: ResearchContext
    ) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        if input_data.plan.steps:
            messages.append(
                HumanMessage(content=f"Current Plan: {input_data.plan.model_dump_json(indent=2)}")
            )

        if (
            input_data.plan_feedback.plan_level_feedback
            or input_data.plan_feedback.step_level_feedbacks
        ):
            messages.append(
                HumanMessage(
                    content=f"Plan Feedback: {input_data.plan_feedback.model_dump_json(indent=2)}"
                )
            )

        if input_data.data_verification.missing_information:
            messages.append(
                HumanMessage(
                    content=(f"Data Gaps: {input_data.data_verification.model_dump_json(indent=2)}")
                )
            )

        return messages
