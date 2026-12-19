"""Hybrid retriever combining exact error-code/config-key matching and BM25."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from solution.kb_loader import KBDocument, extract_config_keys, extract_error_codes
from solution.schemas import TicketInput

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*|[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving hyphenated error codes and underscores."""
    return TOKEN_RE.findall((text or "").lower())


@dataclass
class RetrievalHit:
    """A single retrieved KB document with normalized relevance score."""

    doc: KBDocument
    score: float
    matched_codes: list[str]


class HybridRetriever:
    """Searches past tickets and module notes using exact code match + BM25."""

    def __init__(self, docs: list[KBDocument]) -> None:
        self.docs = docs
        self.ticket_docs = [d for d in docs if d.source_type == "ticket"]
        self.note_docs = [d for d in docs if d.source_type == "module_note"]

        self._ticket_bm25 = (
            BM25Okapi([tokenize(f"{d.title} {d.searchable_text}") for d in self.ticket_docs])
            if self.ticket_docs
            else None
        )
        self._note_bm25 = (
            BM25Okapi([tokenize(d.searchable_text) for d in self.note_docs])
            if self.note_docs
            else None
        )

    def retrieve(
        self,
        ticket: TicketInput,
        top_tickets: int = 5,
        top_notes: int = 2,
    ) -> tuple[list[RetrievalHit], list[RetrievalHit]]:
        """Retrieve top matching past tickets and module notes for a ticket."""
        query_text = " ".join(
            part for part in [ticket.subject, ticket.description, ticket.attachments_text or ""] if part
        )
        query_tokens = tokenize(query_text)
        query_codes = set(extract_error_codes(query_text))
        query_configs = set(extract_config_keys(query_text))

        ticket_hits = self._score_group(
            self.ticket_docs, self._ticket_bm25, query_tokens, query_codes, query_configs, top_tickets
        )
        note_hits = self._score_group(
            self.note_docs, self._note_bm25, query_tokens, query_codes, query_configs, top_notes
        )
        return ticket_hits, note_hits

    @staticmethod
    def _score_group(
        docs: list[KBDocument],
        bm25: BM25Okapi | None,
        query_tokens: list[str],
        query_codes: set[str],
        query_configs: set[str],
        limit: int,
    ) -> list[RetrievalHit]:
        if not docs or bm25 is None or not query_tokens:
            return []

        raw_scores = bm25.get_scores(query_tokens)
        max_bm25 = max(float(max(raw_scores)), 1e-9)

        hits: list[RetrievalHit] = []
        for doc, raw in zip(docs, raw_scores):
            bm25_norm = max(0.0, float(raw)) / max_bm25
            matched_codes = sorted(query_codes.intersection(doc.error_codes))
            matched_configs = query_configs.intersection(doc.config_keys)

            # Exact error-code matches are the strongest signal in ERP support tickets.
            boost = 0.0
            if matched_codes:
                boost += 0.65
            if matched_configs:
                boost += 0.25

            combined = min(1.0, round(0.55 * bm25_norm + boost, 4))
            hits.append(RetrievalHit(doc=doc, score=combined, matched_codes=matched_codes))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]
