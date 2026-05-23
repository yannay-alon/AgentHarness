from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from deepagents.middleware.subagents import SubAgent

from src.research_models.research_state import ResearchContext, ResearchState
from src.stages.base import BaseStage
from src.stages.data_gathering.data import GatheredData
from src.stages.data_gathering.prompt import DATA_GATHERING_SYSTEM_PROMPT
from src.stages.data_gathering.subagent_specs import build_data_gathering_subagents


class DataGathererBuilder(BaseStage[GatheredData]):
    def _get_response_format(self) -> type[GatheredData]:
        return GatheredData

    def _build_system_prompt(self) -> str:
        return DATA_GATHERING_SYSTEM_PROMPT.format()

    def _build_subagents(self) -> Sequence[SubAgent]:
        return build_data_gathering_subagents(self.default_model)

    def _build_tools(self) -> Sequence[BaseTool]:
        return []

    def format_messages(self, input_data: ResearchState, context: ResearchContext) -> list[BaseMessage]:
        messages: list[BaseMessage] = [
            HumanMessage(content=f"Research Question: {input_data.input.research_question}"),
        ]

        if input_data.plan.steps:
            messages.append(HumanMessage(content=f"Research Plan:\n{input_data.plan.model_dump_json(indent=2)}"))

        if input_data.data_verification.missing_information:
            messages.append(
                HumanMessage(
                    content=(
                        f"The last gathering round left some gaps:\n{', '.join(input_data.data_verification.missing_information)}"
                    )
                )
            )

        return messages

