"""Deterministic post-processing, citation verification, and R5 privacy guardrails."""

from __future__ import annotations

import re

from solution.kb_loader import KBDocument
from solution.retriever import RetrievalHit
from solution.schemas import (
    Citation,
    Clarity,
    Classification,
    LLMAnalysisDraft,
    PredictionOutput,
    PublicSolution,
    SolvableByAI,
    TechnicalSolution,
    Telemetry,
    TicketInput,
)

# Patterns that indicate developer-only technical details must not appear in public `solution`.
TECH_LEAK_RE = re.compile(
    r"\b(?:VAL_LOCK|SO_SAVE_REQUEST|HF-[0-9.]+-[0-9]+|kill\s+session|database\s+session|"
    r"assigned\s+developer\s+only|hotfix|sql|restart\s+\w+-worker)\b",
    re.IGNORECASE,
)


def _sanitize_public_text(text: str) -> str:
    """Remove accidental developer-only instructions from public text."""
    if not text:
        return ""
    if TECH_LEAK_RE.search(text):
        return (
            "This issue requires technical team intervention. "
            "It has been escalated to the engineering team; please avoid repeating the failing action until confirmed."
        )
    return text.strip()


def compute_grounded_confidence(
    ticket_hits: list[RetrievalHit],
    note_hits: list[RetrievalHit],
    is_clear: bool,
    solvable: bool,
    has_valid_citations: bool,
) -> float:
    """Compute a grounded confidence score [0, 1] from evidence quality and clarity."""
    if not solvable:
        return 0.85

    top_ticket_score = ticket_hits[0].score if ticket_hits else 0.0
    top_note_score = note_hits[0].score if note_hits else 0.0
    evidence = max(top_ticket_score, 0.75 * top_note_score)

    score = 0.25 + 0.60 * evidence
    if not is_clear:
        score *= 0.75
    if not has_valid_citations:
        score *= 0.60
    return round(max(0.05, min(0.98, score)), 4)


def finalize_prediction(
    ticket: TicketInput,
    draft: LLMAnalysisDraft,
    kb_by_id: dict[str, KBDocument],
    ticket_hits: list[RetrievalHit],
    note_hits: list[RetrievalHit],
    telemetry: Telemetry,
) -> PredictionOutput:
    """Apply deterministic schema, citation, confidence, and R5 privacy guardrails."""
    hit_scores = {h.doc.doc_id: h.score for h in (ticket_hits + note_hits)}

    # 1. Verify citations against actual KB IDs only (R3: never invent a source).
    citations: list[Citation] = []
    seen_ids: set[str] = set()
    for cid in draft.cited_ids:
        if cid in kb_by_id and cid not in seen_ids:
            doc = kb_by_id[cid]
            quote = draft.cited_quotes.get(cid)
            if quote:
                quote = quote[:500]
            citations.append(
                Citation(
                    source_type=doc.source_type,
                    id=cid,
                    relevance=round(hit_scores.get(cid, 0.5), 4),
                    quote=quote,
                )
            )
            seen_ids.add(cid)

    # If the LLM cited nothing but we have a strong exact-code match, attach top evidence.
    if not citations and ticket_hits and ticket_hits[0].matched_codes:
        top = ticket_hits[0]
        citations.append(
            Citation(
                source_type="ticket",
                id=top.doc.doc_id,
                relevance=top.score,
                quote=None,
            )
        )

    similar_ids = [h.doc.doc_id for h in ticket_hits[:3] if h.score >= 0.35]

    # 2. Enforce R2 clarity invariant: suggested_rewrite must be non-null when is_clear is false.
    suggested_rewrite = draft.suggested_rewrite
    if not draft.is_clear and not (suggested_rewrite and suggested_rewrite.strip()):
        missing = ", ".join(draft.missing_information) if draft.missing_information else "error details and reproduction steps"
        suggested_rewrite = f"{ticket.subject}: {ticket.description} (Please provide: {missing}.)"

    # 3. Enforce R1 & R5 visibility and solution separation.
    if not draft.solvable_by_ai_value:
        visibility = "manual"
        requires_tech = False
        solution = None
        technical_solution = None
    elif draft.requires_technical_team:
        visibility = "technical_restricted"
        requires_tech = True
        safe_summary = _sanitize_public_text(draft.public_summary) or (
            "This issue requires technical investigation and has been escalated to the technical team."
        )
        safe_steps = [
            s for s in (_sanitize_public_text(step) for step in draft.public_steps) if s
        ] or ["Pause repeating the failing operation until the technical team confirms the fix."]
        solution = PublicSolution(summary=safe_summary, steps=safe_steps, audience=draft.public_audience)
        technical_solution = TechnicalSolution(
            root_cause_hypothesis=draft.technical_root_cause or "Requires developer investigation of logs and system state.",
            fix_steps=draft.technical_fix_steps or ["Inspect application logs and database state for the reported error."],
            affected_components=draft.affected_components,
        )
    else:
        visibility = "direct"
        requires_tech = False
        summary = _sanitize_public_text(draft.public_summary) or "Review the cited knowledge-base steps below."
        steps = [_sanitize_public_text(s) for s in draft.public_steps if s.strip()]
        solution = PublicSolution(summary=summary, steps=steps, audience=draft.public_audience)
        technical_solution = None

    confidence = compute_grounded_confidence(
        ticket_hits=ticket_hits,
        note_hits=note_hits,
        is_clear=draft.is_clear,
        solvable=draft.solvable_by_ai_value,
        has_valid_citations=bool(citations),
    )

    return PredictionOutput(
        ticket_id=ticket.ticket_id,
        solvable_by_ai=SolvableByAI(
            value=draft.solvable_by_ai_value,
            confidence=confidence,
            reason=draft.solvable_by_ai_reason[:400],
        ),
        clarity=Clarity(
            is_clear=draft.is_clear,
            missing_information=draft.missing_information,
            suggested_rewrite=suggested_rewrite if not draft.is_clear else None,
        ),
        classification=Classification(module=draft.module),
        requires_technical_team=requires_tech,
        visibility=visibility,
        solution=solution,
        technical_solution=technical_solution,
        citations=citations,
        similar_ticket_ids=similar_ids,
        confidence=confidence,
        telemetry=telemetry,
        debug={
            "top_ticket_hits": [(h.doc.doc_id, h.score, h.matched_codes) for h in ticket_hits],
            "top_note_hits": [(h.doc.doc_id, h.score) for h in note_hits],
        },
    )


def fallback_prediction(ticket: TicketInput, error_msg: str, latency_ms: float, model: str) -> PredictionOutput:
    """Safe fallback prediction so `predict` never skips a ticket on failure."""
    return PredictionOutput(
        ticket_id=ticket.ticket_id,
        solvable_by_ai=SolvableByAI(
            value=False,
            confidence=0.0,
            reason=f"Routed to manual review due to processing error: {error_msg}"[:400],
        ),
        clarity=Clarity(
            is_clear=False,
            missing_information=["manual_triage_required"],
            suggested_rewrite=f"{ticket.subject}: {ticket.description}",
        ),
        classification=Classification(module="other"),
        requires_technical_team=False,
        visibility="manual",
        solution=None,
        technical_solution=None,
        citations=[],
        similar_ticket_ids=[],
        confidence=0.0,
        telemetry=Telemetry(
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            model=model,
        ),
    )
