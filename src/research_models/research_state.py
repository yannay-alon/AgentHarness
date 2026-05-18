from pydantic import BaseModel

from src.stages.clarification.clarification import ClarificationAnswers, ClarificationQuestions
from src.stages.planning.plan import Plan, PlanFeedback


class ResearchContext(BaseModel):
    pass


class ResearchInputState(BaseModel):
    research_question: str


class ResearchOutputState(BaseModel):
    pass


class ResearchState(BaseModel):
    input: ResearchInputState
    
    clarification_questions: ClarificationQuestions | None = None
    clarification_answers: ClarificationAnswers | None = None
    is_clarified: bool = False

    plan: Plan | None = None
    plan_feedback: PlanFeedback | None = None

    output: ResearchOutputState | None = None
