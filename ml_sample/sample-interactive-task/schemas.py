from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EmployeeCount(StrictModel):
    min: int | None = Field(default=None, ge=0)
    max: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_range(self):
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("employee_count.min must not exceed max")
        return self


class AIRelated(StrictModel):
    required: bool | None = None
    technologies: list[str] | None = None
    use_cases: list[str] | None = None
    commercial_offering_required: bool | None = None


class SearchConditions(StrictModel):
    industry: list[str] | None = None
    headquarters_location: list[str] | None = None
    employee_count: EmployeeCount | None = None
    ai_related: AIRelated = Field(default_factory=AIRelated)


ConditionField = Literal[
    "industry",
    "headquarters_location",
    "all_employee_count",
    "employee_count.min",
    "employee_count.max",
    "ai_related.required",
    "ai_related.technologies",
    "ai_related.use_cases",
    "ai_related.commercial_offering_required",
]


class ConditionUpdate(StrictModel):
    field: ConditionField
    operation: Literal["set", "add", "remove", "delete"]
    value: list[str] | int | bool | None = None


class Extraction(StrictModel):
    assistant_message: str = ""
    intent: Literal["modify", "answer", "new_request", "unclear"]
    condition_updates: list[ConditionUpdate] = Field(default_factory=list)
    missing_information: list[Literal["ai_related", "ai_scope"]] = Field(default_factory=list)
    next_action: Literal["ask_clarification", "confirm_conditions", "complete"] = "ask_clarification"
