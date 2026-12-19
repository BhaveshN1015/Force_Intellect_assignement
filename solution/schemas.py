"""Pydantic models matching the repository JSON schemas."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TicketInput(BaseModel):
    """Schema for an incoming support ticket (ticket_input.schema.json)."""

    ticket_id: str
    created_at: str
    client_id: str
    priority: Optional[Literal["P1", "P2", "P3", "P4"]] = None
    module: Optional[str] = None
    subject: str
    description: str
    attachments_text: Optional[str] = None


class SolvableByAI(BaseModel):
    """R1 decision: whether AI should attempt to handle the ticket."""

    value: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=400)


class Clarity(BaseModel):
    """R2 decision: whether the ticket has enough information."""

    is_clear: bool
    missing_information: list[str] = Field(default_factory=list)
    suggested_rewrite: Optional[str] = None


class Classification(BaseModel):
    """R6 decision: ERP module classification."""

    module: Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]


class PublicSolution(BaseModel):
    """Safe-to-show non-technical solution."""

    summary: str
    steps: list[str] = Field(default_factory=list)
    audience: Literal["client", "functional", "support", "developer"] = "client"


class TechnicalSolution(BaseModel):
    """Developer-only technical fix (R5)."""

    root_cause_hypothesis: str
    fix_steps: list[str] = Field(default_factory=list)
    affected_components: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """Knowledge-base source citation (R3)."""

    source_type: Literal["ticket", "module_note"]
    id: str
    relevance: float = Field(ge=0.0, le=1.0)
    quote: Optional[str] = Field(default=None, max_length=500)


class Telemetry(BaseModel):
    """Cost and latency tracking per ticket (R8)."""

    latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    model: str


class PredictionOutput(BaseModel):
    """Complete prediction output contract (prediction.schema.json)."""

    ticket_id: str
    solvable_by_ai: SolvableByAI
    clarity: Clarity
    classification: Classification
    requires_technical_team: bool
    visibility: Literal["direct", "technical_restricted", "manual"]
    solution: Optional[PublicSolution] = None
    technical_solution: Optional[TechnicalSolution] = None
    citations: list[Citation] = Field(default_factory=list)
    similar_ticket_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    telemetry: Telemetry
    debug: Optional[dict[str, Any]] = None


class LLMAnalysisDraft(BaseModel):
    """Structured JSON schema requested from the LLM before deterministic guardrails."""

    solvable_by_ai_value: bool
    solvable_by_ai_reason: str = Field(max_length=400)
    is_clear: bool
    missing_information: list[str] = Field(default_factory=list)
    suggested_rewrite: Optional[str] = None
    module: Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]
    requires_technical_team: bool
    public_summary: str = ""
    public_steps: list[str] = Field(default_factory=list)
    public_audience: Literal["client", "functional", "support", "developer"] = "client"
    technical_root_cause: str = ""
    technical_fix_steps: list[str] = Field(default_factory=list)
    affected_components: list[str] = Field(default_factory=list)
    cited_ids: list[str] = Field(default_factory=list)
    cited_quotes: dict[str, str] = Field(default_factory=dict)

    @field_validator("missing_information", "public_steps", "technical_fix_steps", "affected_components", "cited_ids", mode="before")
    @classmethod
    def _none_to_list(cls, v: Any) -> list[str]:
        return [] if v is None else list(v)
