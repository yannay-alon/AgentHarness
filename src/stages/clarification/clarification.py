import uuid
from enum import StrEnum

from pydantic import BaseModel, Field


class ClarificationTarget(StrEnum):
    USER = "user"
    DICTIONARY = "dictionary"
    WEB_SEARCH = "web_search"


class ClarificationQuestion(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    target: ClarificationTarget = Field(
        default=ClarificationTarget.USER,
        description=(
            f"Indicates where or from whom the clarification should be sought. "
            f"'{ClarificationTarget.USER}': for missing requirements, preferences, or specifications. Anything that should be clarified by the user. "
            f"'{ClarificationTarget.DICTIONARY}': for defining unknown terms, acronyms, or concepts. "
            f"'{ClarificationTarget.WEB_SEARCH}': for general knowledge or facts missing from the available data."
        ),
    )


class ClarificationQuestions(BaseModel):
    questions: list[ClarificationQuestion] = Field(default_factory=list)


class ClarificationAnswer(BaseModel):
    question_id: str
    answer: str


class ClarificationAnswers(BaseModel):
    answers: list[ClarificationAnswer] = Field(default_factory=list)
