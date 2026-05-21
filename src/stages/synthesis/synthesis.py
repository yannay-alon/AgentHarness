from pydantic import BaseModel, Field

class SupportedAnswerPart(BaseModel):
    answer_part: str
    supporting_evidence_ids: list[str] = Field(default_factory=list)

class Synthesis(BaseModel):
    full_answer: list[SupportedAnswerPart] = Field(default_factory=list)

