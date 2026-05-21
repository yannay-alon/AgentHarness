from langchain_core.messages import BaseMessage, HumanMessage

from src.research_models.research_state import ResearchContext, ResearchState
from src.stages.base import BaseStage
from src.stages.synthesis.prompt import SYNTHESIS_SYSTEM_PROMPT
from src.stages.synthesis.synthesis import Synthesis


class SynthesizerBuilder(BaseStage[Synthesis]):
    def _get_response_format(self) -> type[Synthesis]:
        return Synthesis

    def _build_system_prompt(self) -> str:
        return SYNTHESIS_SYSTEM_PROMPT.format()

    def format_messages(
        self, input_data: ResearchState, context: ResearchContext
    ) -> list[BaseMessage]:
        messages: list[BaseMessage] = [
            HumanMessage(content=f"Research Question: {input_data.input.research_question}"),
        ]

        if input_data.gathered_data.evidence_items:
            messages.append(
                HumanMessage(
                    content=f"Gathered Data:\n{input_data.gathered_data.model_dump_json(indent=2)}"
                )
            )

        if input_data.data_verification.missing_information or not input_data.data_verification.is_sufficient:
            messages.append(
                HumanMessage(
                    content=(
                        f"Verification:\n{input_data.data_verification.model_dump_json(indent=2)}"
                    )
                )
            )
        return messages
