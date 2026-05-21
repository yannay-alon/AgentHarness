from pydantic import BaseModel, Field


class DataVerification(BaseModel):
    is_sufficient: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_information: list[str] = Field(default_factory=list)
    notes: str = ""

