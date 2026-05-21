from langchain_core.messages import BaseMessage, HumanMessage

from src.stages.base import BaseStage
from src.stages.clarification.clarification import ClarificationQuestions
from src.stages.clarification.prompt import (
    CLARIFICATION_SYSTEM_PROMPT,
    format_clarifications,
)
from src.research_models.research_state import ResearchContext, ResearchState


class QuestionClarifier(BaseStage[ClarificationQuestions]):
    def _build_system_prompt(self) -> str | None:
        return CLARIFICATION_SYSTEM_PROMPT.format()

    def _get_response_format(self) -> type[ClarificationQuestions]:
        return ClarificationQuestions

    def format_messages(
        self, input_data: ResearchState, context: ResearchContext
    ) -> list[BaseMessage]:
        messages: list[BaseMessage] = [HumanMessage(content=input_data.input.research_question)]

        if input_data.clarification_questions and input_data.clarification_answers:
            formatted_clarifications = format_clarifications(
                input_data.clarification_questions, input_data.clarification_answers
            )
            for message in formatted_clarifications:
                messages.append(message)

        return messages
