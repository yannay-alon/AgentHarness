from pydantic import BaseModel, Field

from src.stages.clarification.clarification import ClarificationAnswers, ClarificationQuestions
from src.stages.data_gathering.data import GatheredData
from src.stages.data_verification.verification import DataVerification
from src.stages.planning.plan import Plan, PlanFeedback
from src.stages.synthesis.synthesis import Synthesis


class ResearchContext(BaseModel):
    pass


class ResearchInputState(BaseModel):
    research_question: str


class ResearchOutputState(BaseModel):
    gathered_data: GatheredData = Field(default_factory=GatheredData)
    synthesis: Synthesis = Field(default_factory=Synthesis)


class ResearchState(BaseModel):
    input: ResearchInputState

    clarification_questions: ClarificationQuestions = Field(default_factory=ClarificationQuestions)
    clarification_answers: ClarificationAnswers = Field(default_factory=ClarificationAnswers)
    is_clarified: bool = False

    plan: Plan = Field(default_factory=Plan)
    plan_feedback: PlanFeedback = Field(default_factory=PlanFeedback)

    gathered_data: GatheredData = Field(default_factory=GatheredData)
    data_verification: DataVerification = Field(default_factory=DataVerification)
    synthesis: Synthesis = Field(default_factory=Synthesis)

    output: ResearchOutputState = Field(default_factory=ResearchOutputState)
