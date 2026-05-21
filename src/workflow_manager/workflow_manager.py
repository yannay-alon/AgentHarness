from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from src.research_models.research_state import (
    ResearchContext,
    ResearchState,
)
from src.stages.clarification.builder import QuestionClarifier
from src.stages.clarification.clarification import ClarificationQuestions
from src.stages.planning.builder import PlannerBuilder


class WorkflowManager:
    def __init__(self, default_model: BaseChatModel) -> None:
        self.graph = self._build_graph().compile()

        self.question_clarifyer = QuestionClarifier(default_model)
        self.planner = PlannerBuilder(default_model)

    def _build_graph(self) -> StateGraph[ResearchState]:
        graph = StateGraph(
            state_schema=ResearchState,
            context_schema=ResearchContext,
        )
        graph.add_node(self.clarify_research_question.__name__, self.clarify_research_question)
        graph.add_node(self.get_clarification_answers.__name__, self.get_clarification_answers)
        graph.add_node(self.plan.__name__, self.plan)
        graph.add_node(self.get_plan_feedback.__name__, self.get_plan_feedback)
        graph.add_node(self.replan_with_feedback.__name__, self.replan_with_feedback)
        graph.add_node(self.gather_data.__name__, self.gather_data)
        graph.add_node(self.verify_gathered_data.__name__, self.verify_gathered_data)
        graph.add_node(self.replan_with_gaps.__name__, self.replan_with_gaps)
        graph.add_node(self.synthesize_answer.__name__, self.synthesize_answer)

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
        graph.add_edge(self.replan_with_gaps.__name__, self.gather_data.__name__)
        graph.add_edge(self.synthesize_answer.__name__, END)

        return graph

    async def clarify_research_question(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        research_state.is_clarified = True
        return research_state
        context = runtime.context
        clarification_questions = await self.question_clarifyer.ainvoke(research_state, context)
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
        # TODO: Add HITL to answer the questions
        pass

    async def plan(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        context = runtime.context
        plan = await self.planner.ainvoke(research_state, context)
        research_state.plan = plan
        return research_state


    async def replan_with_feedback(
            self,
            research_state: ResearchState,
            runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        pass

    async def get_plan_feedback(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        pass

    def is_plan_approved(self, research_state: ResearchState) -> bool:
        pass

    async def gather_data(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        pass

    async def verify_gathered_data(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        pass

    def is_data_sufficient(self, research_state: ResearchState) -> bool:
        pass

    async def replan_with_gaps(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        pass

    async def synthesize_answer(
        self,
        research_state: ResearchState,
        runtime: Runtime[ResearchContext],
    ) -> ResearchState:
        pass
