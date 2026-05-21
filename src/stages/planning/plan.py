import uuid

from pydantic import BaseModel, Field, computed_field


class PlanStep(BaseModel):
    step_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    description: str
    dependencies: list[str] = Field(
        default_factory=list,
        description="All step_ids that must be completed before this step can be executed",
    )


class Plan(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list)


class PlanFeedback(BaseModel):
    plan_level_feedback: str = ""
    step_level_feedbacks: dict[str, str] = Field(default_factory=dict)

    @computed_field
    @property
    def is_plan_approved(self) -> bool:
        if self.plan_level_feedback:
            return False
        if self.step_level_feedbacks:
            return False
        return True
