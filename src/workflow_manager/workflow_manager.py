from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from src.research_models.research_state import (
    ResearchContext,
    ResearchOutputState,
    ResearchState,
)
from src.stages.clarification.builder import QuestionClarifier
from src.stages.clarification.clarification import ClarificationAnswers, ClarificationQuestions
from src.stages.data_gathering.builder import DataGathererBuilder
from src.stages.data_verification.builder import DataVerifierBuilder
from src.stages.planning.builder import PlannerBuilder, RePlannerBuilder
from src.stages.planning.plan import PlanFeedback
from src.stages.synthesis.builder import SynthesizerBuilder


class WorkflowManager:
    def __init__(self, default_model: BaseChatModel) -> None:
        self.question_clarifier = QuestionClarifier(default_model)
        self.planner = PlannerBuilder(default_model)
        self.replanner = RePlannerBuilder(default_model)
        self.data_gatherer = DataGathererBuilder(default_model)
        self.data_verifier = DataVerifierBuilder(default_model)
        self.synthesizer = SynthesizerBuilder(default_model)

        self.graph = self._build_graph().compile()

    def _build_graph(self) -> StateGraph[ResearchState]:
        graph = StateGraph(
            state_schema=ResearchState,
            context_schema=ResearchContext,
        )
        graph.add_node(self.clarify_research_question.__name__, cast(Any, self.clarify_research_question))
        graph.add_node(self.get_clarification_answers.__name__, cast(Any, self.get_clarification_answers))
        graph.add_node(self.plan.__name__, cast(Any, self.plan))
        graph.add_node(self.get_plan_feedback.__name__, cast(Any, self.get_plan_feedback))
        graph.add_node(self.replan_with_feedback.__name__, cast(Any, self.replan_with_feedback))
        graph.add_node(self.gather_data.__name__, cast(Any, self.gather_data))
        graph.add_node(self.verify_gathered_data.__name__, cast(Any, self.verify_gathered_data))
        graph.add_node(self.replan_with_gaps.__name__, cast(Any, self.replan_with_gaps))
        graph.add_node(self.synthesize_answer.__name__, cast(Any, self.synthesize_answer))

        graph.add_edge(START, self.clarify_research_question.__name__)
        graph.add_conditional_edges(
            self.clarify_research_question.__name__,
            self.is_question_clarified,
            {True: self.plan.__name__, False: self.get_clarification_answers.__name__}
        )
        graph.add_edge(self.get_clarification_answers.__name__, self.clarify_research_question.__name__)
        graph.add_edge(self.plan.__name__, self.get_plan_feedback.__name__)
        graph.add_conditional_edges(
            self.get_plan_feedback.__name__,
            self.is_plan_approved,
            {True: self.gather_data.__name__, False: self.replan_with_feedback.__name__}
        )
        graph.add_edge(self.gather_data.__name__, self.verify_gathered_data.__name__)
        graph.add_conditional_edges(
            self.verify_gathered_data.__name__,
            self.is_data_sufficient,
            {True: self.synthesize_answer.__name__, False: self.replan_with_gaps.__name__}
        )
        graph.add_edge(self.replan_with_feedback.__name__, self.get_plan_feedback.__name__)
        graph.add_edge(self.replan_with_gaps.__name__, self.gather_data.__name__)
        graph.add_edge(self.synthesize_answer.__name__, END)

        return graph

    async def clarify_research_question(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        context = runtime.context
        clarification_questions = await self.question_clarifier.ainvoke(research_state, context)
        if len(clarification_questions.questions) == 0:
            research_state.is_clarified = True
        else:
            if research_state.clarification_questions is None:
                current_questions = []
            else:
                current_questions = research_state.clarification_questions.questions
            research_state.clarification_questions = ClarificationQuestions(
                questions=current_questions + clarification_questions.questions
            )
        return research_state


    def is_question_clarified(self, research_state: ResearchState) -> bool:
        return research_state.is_clarified

    async def get_clarification_answers(
            self,
            research_state: ResearchState,
            runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        if not research_state.clarification_questions.questions:
            research_state.is_clarified = True
            return research_state

        # TODO: Replace with user-provided answers via WebSocket HITL.
        research_state.clarification_answers = ClarificationAnswers(answers=[])
        # Temporary behavior: proceed until HITL is wired, rather than looping forever.
        research_state.is_clarified = True
        return research_state

    async def plan(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        plan = await self.planner.ainvoke(research_state, runtime.context)
        research_state.plan = plan
        return research_state


    async def replan_with_feedback(
            self,
            research_state: ResearchState,
            runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        research_state.plan = await self.replanner.ainvoke(research_state, runtime.context)
        return research_state

    async def get_plan_feedback(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        # TODO: Replace with user-provided feedback via WebSocket HITL.
        research_state.plan_feedback = PlanFeedback()
        return research_state

    def is_plan_approved(self, research_state: ResearchState) -> bool:
        return research_state.plan_feedback.is_plan_approved

    async def gather_data(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        research_state.gathered_data = await self.data_gatherer.ainvoke(research_state, runtime.context)
        return research_state

    async def verify_gathered_data(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        research_state.data_verification = await self.data_verifier.ainvoke(research_state, runtime.context)
        return research_state

    def is_data_sufficient(self, research_state: ResearchState) -> bool:
        return research_state.data_verification.is_sufficient

    async def replan_with_gaps(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        research_state.plan = await self.replanner.ainvoke(research_state, runtime.context)
        return research_state

    async def synthesize_answer(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        synthesis = await self.synthesizer.ainvoke(research_state, runtime.context)
        research_state.synthesis = synthesis
        research_state.output = ResearchOutputState(
            gathered_data=research_state.gathered_data,
            synthesis=synthesis,
        )
        return research_state
