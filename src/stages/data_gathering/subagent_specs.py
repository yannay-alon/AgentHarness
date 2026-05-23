from langchain_core.language_models import BaseChatModel
from deepagents.middleware.subagents import SubAgent

from src.stages.data_gathering.prompt import (
    STRUCTURED_SEARCH_SUBAGENT_PROMPT,
    UNSTRUCTURED_SEARCH_SUBAGENT_PROMPT,
)
from src.tools.tools import search_structured_data, search_unstructured_documents


def build_data_gathering_subagents(default_model: BaseChatModel) -> list[SubAgent]:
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


