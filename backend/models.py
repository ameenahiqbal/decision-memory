from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CaptureRequest(BaseModel):
    raw_input: str = Field(min_length=1, max_length=100_000)
    source: str = "manual"
    capture_scope: str = "manual"

    @field_validator("raw_input", "source", "capture_scope")
    @classmethod
    def strip_required_strings(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value


class GeminiDecisionCandidate(BaseModel):
    decision_found: bool
    decision: str | None = None
    reasoning: str | None = None
    alternatives_rejected: list[str] = Field(default_factory=list)

    @field_validator("decision", "reasoning")
    @classmethod
    def strip_optional_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip()
        return value or None

    @field_validator("alternatives_rejected")
    @classmethod
    def strip_alternatives(cls, values: list[str]) -> list[str]:
        return [value.strip() for value in values if value.strip()]

    @model_validator(mode="after")
    def require_decision_when_found(self) -> "GeminiDecisionCandidate":
        if self.decision_found and self.decision is None:
            raise ValueError("decision is required when decision_found is true")

        if not self.decision_found:
            self.decision = None
            self.reasoning = None
            self.alternatives_rejected = []

        return self


class CaptureResponse(GeminiDecisionCandidate):
    raw_input: str
    source: str
    capture_scope: str


class ConfirmRequest(BaseModel):
    confirmation_id: UUID
    raw_input: str = Field(min_length=1, max_length=100_000)
    source: str = Field(min_length=1)
    capture_scope: str = Field(min_length=1)
    decision: str = Field(min_length=1, max_length=2_000)
    reasoning: str | None = Field(default=None, max_length=4_000)
    alternatives_rejected: list[str] = Field(default_factory=list)

    @field_validator("raw_input", "source", "capture_scope", "decision")
    @classmethod
    def strip_required_strings(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("reasoning")
    @classmethod
    def strip_optional_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip()
        return value or None

    @field_validator("alternatives_rejected")
    @classmethod
    def strip_alternatives(cls, values: list[str]) -> list[str]:
        return [value.strip() for value in values if value.strip()]


class SavedDecisionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    decision: str
    reasoning: str | None
    alternatives_rejected: list[str]
    status: Literal["active", "revisited", "superseded"]
    source: str | None
    capture_scope: str | None
    confirmation_id: UUID | None
    created_at: datetime


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1_000)

    @field_validator("question")
    @classmethod
    def strip_required_strings(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value


class RetrievedDecision(BaseModel):
    id: int
    decision: str
    reasoning: str | None
    alternatives_rejected: list[str]
    created_at: datetime
    similarity: float


class AskResponse(BaseModel):
    answer_found: bool
    answer:  str | None = None
    retrieved_decisions: list[RetrievedDecision] = Field(default_factory=list)
    best_similarity: float | None = None

    @model_validator(mode="after")
    def require_answer_when_found(self) -> "AskResponse":
        if self.answer_found and self.answer is None:
            raise ValueError("answer is required when answer_found is true")    
        if not self.answer_found:
            self.answer = None
            self.retrieved_decisions = []
        return self    