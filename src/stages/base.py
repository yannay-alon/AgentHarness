import textwrap
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, Sequence
from typing import TypeVar, Generic

from deepagents import create_deep_agent
from deepagents.middleware.subagents import CompiledSubAgent, SubAgent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from src.research_models.research_state import ResearchContext, ResearchState


OutputT = TypeVar("OutputT", bound=BaseModel)


class BaseStage(Generic[OutputT], ABC):
    def __init__(
        self,
        default_model: BaseChatModel,
    ):
        self.default_model = default_model

        self.tools = self._build_tools()
        self.system_prompt = self._build_system_prompt()
        self.middlewares = self._build_middlewares()
        self.response_format = self._get_response_format()

        self.agent_graph = self._build()

    @abstractmethod
    def _get_response_format(self) -> type[OutputT]:
        pass

    def _build_tools(self) -> Sequence[BaseTool] | None:
        return None

    def _build_system_prompt(self) -> str | None:
        return None

    def _build_middlewares(self) -> Sequence[AgentMiddleware]:
        return []

    def _build_subagents(self) -> Sequence[SubAgent | CompiledSubAgent] | None:
        return None

    def _build(self) -> CompiledStateGraph:
        return create_deep_agent(
            model=self.default_model,
            tools=self.tools,
            system_prompt=self.system_prompt,
            subagents=self._build_subagents(),
            context_schema=ResearchContext,
            response_format=self.response_format,
            middleware=self.middlewares,
        )

    @abstractmethod
    def format_messages(
        self,
        input_data: ResearchState,
        context: ResearchContext,
    ) -> list[BaseMessage]:
        pass

    async def ainvoke(
        self,
        input_data: ResearchState,
        context: ResearchContext,
        configuration: dict | None = None,
        **kwargs,
    ) -> OutputT:
        response = await self.agent_graph.ainvoke(
            *self._prepare_call_arguments(input_data, context, configuration), **kwargs
        )
        return response['structured_response']

    async def astream(
        self,
        input_data: ResearchState,
        context: ResearchContext,
        configuration: dict | None = None,
        **kwargs,
    ) -> AsyncIterable[OutputT]:
        stream = self.agent_graph.astream(
            *self._prepare_call_arguments(input_data, context, configuration), **kwargs
        )
        async for chunk in stream:
            yield chunk

    def _prepare_call_arguments(
        self,
        input_data: ResearchState,
        context: ResearchContext,
        configuration: dict | None = None,
    ) -> list[dict]:
        messages = self.format_messages(input_data, context)

        response_format_prompt = textwrap.dedent(
            f"""
            Your response must be a valid JSON object according to the following schema:
            {self.response_format.model_json_schema()}
            """
        ).strip()

        system_prompt = self.system_prompt or ""
        system_prompt += "\n\n" + response_format_prompt
        messages.insert(0, SystemMessage(content=system_prompt))

        invoke_arguments = [{"messages": messages}]
        if configuration is not None:
            invoke_arguments.append({"configurable": configuration})

        return invoke_arguments

