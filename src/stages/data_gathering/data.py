import uuid
from enum import StrEnum

from pydantic import BaseModel, Field


class EvidenceSourceType(StrEnum):
    UNSTRUCTURED_DOCUMENT = "unstructured_document"
    STRUCTURED_DATA = "structured_data"


class EvidenceItem(BaseModel):
    evidence_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_type: EvidenceSourceType
    source_name: str
    snippet: str
    relevance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: dict[str, str] = Field(default_factory=dict)


class GatheredData(BaseModel):
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    summary: str = ""

