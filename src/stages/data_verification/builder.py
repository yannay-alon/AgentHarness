from langchain_core.messages import BaseMessage, HumanMessage

from src.research_models.research_state import ResearchContext, ResearchState
from src.stages.base import BaseStage
from src.stages.data_verification.prompt import DATA_VERIFICATION_SYSTEM_PROMPT
from src.stages.data_verification.verification import DataVerification


class DataVerifierBuilder(BaseStage[DataVerification]):
    def _get_response_format(self) -> type[DataVerification]:
        return DataVerification

    def _build_system_prompt(self) -> str:
        return DATA_VERIFICATION_SYSTEM_PROMPT.format()

    def format_messages(self, input_data: ResearchState, context: ResearchContext) -> list[BaseMessage]:
        messages: list[BaseMessage] = [
            HumanMessage(content=f"Research Question: {input_data.input.research_question}"),
        ]

        if input_data.plan.steps:
            messages.append(HumanMessage(content=f"Plan: {input_data.plan.model_dump_json(indent=2)}"))

        if input_data.gathered_data.evidence_items:
            messages.append(
                HumanMessage(content=f"Gathered Data:\n{input_data.gathered_data.model_dump_json(indent=2)}")
            )

        return messages

