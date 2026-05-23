from __future__ import annotations

from abc import ABC
from collections.abc import Sequence
from typing import Literal, cast

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool

from src.research_models.research_state import ResearchContext, ResearchState
from src.stages.base import BaseStage
from src.stages.data_gathering.data import EvidenceSourceType, GatheredData
from src.stages.data_gathering.prompt import (
    STRUCTURED_SEARCH_SUBAGENT_PROMPT,
    UNSTRUCTURED_SEARCH_SUBAGENT_PROMPT,
)
from src.tools.tools import search_structured_data, search_unstructured_documents


class BaseSearchSubagentBuilder(BaseStage[GatheredData], ABC):
    search_tool: BaseTool
    source_type: EvidenceSourceType
    focus: Literal["unstructured", "structured"]

    def __init__(
        self,
        default_model: BaseChatModel,
        *,
        search_tool: BaseTool,
        source_type: EvidenceSourceType,
        focus: Literal["unstructured", "structured"],
    ) -> None:
        self.search_tool = search_tool
        self.source_type = source_type
        self.focus = focus
        super().__init__(default_model)

    def _get_response_format(self) -> type[GatheredData]:
        return GatheredData

    def _build_tools(self) -> Sequence[BaseTool]:
        return [self.search_tool]

    def _build_middlewares(self) -> Sequence[AgentMiddleware]:
        return []

    def _build_system_prompt(self) -> str:
        if self.focus == "unstructured":
            return UNSTRUCTURED_SEARCH_SUBAGENT_PROMPT.format()
        return STRUCTURED_SEARCH_SUBAGENT_PROMPT.format()

    def format_messages(self, input_data: ResearchState, context: ResearchContext) -> list[BaseMessage]:
        return [
            HumanMessage(content=f"Research question or search target: {input_data.input.research_question}"),
        ]


def build_data_gathering_subagents(default_model: BaseChatModel) -> list[dict]:
    return [
        {
            "name": "unstructured-search",
            "description": (
                "Searches unstructured sources such as documents, reports, notes, and articles, "
                "then returns concise evidence items from those sources."
            ),
            "system_prompt": UNSTRUCTURED_SEARCH_SUBAGENT_PROMPT.format(),
            "model": default_model,
            "tools": [search_unstructured_documents],
        },
        {
            "name": "structured-search",
            "description": (
                "Searches structured sources such as tables, records, and transactional data, "
                "then returns concise evidence items from those sources."
            ),
            "system_prompt": STRUCTURED_SEARCH_SUBAGENT_PROMPT.format(),
            "model": default_model,
            "tools": [search_structured_data],
        },
    ]


class UnstructuredSearchSubagentBuilder(BaseSearchSubagentBuilder):
    def __init__(self, default_model: BaseChatModel) -> None:
        super().__init__(
            default_model,
            search_tool=cast(BaseTool, cast(object, search_unstructured_documents)),
            source_type=EvidenceSourceType.UNSTRUCTURED_DOCUMENT,
            focus="unstructured",
        )


class StructuredSearchSubagentBuilder(BaseSearchSubagentBuilder):
    def __init__(self, default_model: BaseChatModel) -> None:
        super().__init__(
            default_model,
            search_tool=cast(BaseTool, cast(object, search_structured_data)),
            source_type=EvidenceSourceType.STRUCTURED_DATA,
            focus="structured",
        )
