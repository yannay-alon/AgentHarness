import asyncio

from langchain_core.callbacks import BaseCallbackHandler
from langchain_google_genai import ChatGoogleGenerativeAI

from src.research_models.research_state import ResearchContext, ResearchInputState, ResearchState
from src.workflow_manager.workflow_manager import WorkflowManager

class CustomHandler(BaseCallbackHandler):
    def on_llm_start(
        self, serialized, prompts, **kwargs
    ):
        formatted_prompts = "\n".join(prompts)
        print(formatted_prompts)

async def main():
    workflow = WorkflowManager(ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite"))

    await workflow.graph.ainvoke(
        ResearchState(
            input=ResearchInputState(research_question="What is the meaning of life?")
        ),
        context=ResearchContext(),
        config={"callbacks": [CustomHandler()]}
    )


if __name__ == "__main__":
    asyncio.run(main())
