import asyncio
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_google_genai import ChatGoogleGenerativeAI

from src.research_models.research_state import ResearchContext, ResearchInputState, ResearchState
from src.workflow_manager.workflow_manager import WorkflowManager


class CustomHandler(BaseCallbackHandler):
    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        formatted_prompts = "\n".join(prompts)
        print("=" * 20)
        print(formatted_prompts)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        formatted_answer = response.generations[0][0].text
        print(formatted_answer)
        print("=" * 20)


async def main():
    workflow = WorkflowManager(ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite"))

    user_query = input("Enter your question:")
    await workflow.graph.ainvoke(
        ResearchState(input=ResearchInputState(research_question=user_query)),
        context=ResearchContext(),
        config={"callbacks": [CustomHandler()]},
    )


if __name__ == "__main__":
    asyncio.run(main())
