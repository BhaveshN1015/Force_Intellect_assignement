"""Evaluation metrics calculation matching validation/VALIDATION.md."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from solution.analyzer import TicketAnalyzer
from solution.schemas import PredictionOutput, TicketInput


def compute_f1(y_true: list[bool], y_pred: list[bool]) -> float:
    """Compute binary F1 score with VALIDATION.md special cases."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)

    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return round((2.0 * tp) / (2.0 * tp + fp + fn), 4)


def calculate_metrics(
    gold_items: list[dict[str, Any]],
    predictions: list[PredictionOutput],
) -> dict[str, float]:
    """Compute the 5 required metrics rounded to 4 decimal places."""
    n = len(gold_items)
    if n == 0:
        return {
            "solvability_accuracy": 0.0,
            "clarity_f1": 0.0,
            "technical_routing_f1": 0.0,
            "citation_hit_rate": 0.0,
            "avg_cost_usd_per_ticket": 0.0,
        }

    solv_matches = 0
    clarity_true: list[bool] = []
    clarity_pred: list[bool] = []
    tech_true: list[bool] = []
    tech_pred: list[bool] = []

    citation_eligible = 0
    citation_hits = 0
    total_cost = 0.0

    for item, pred in zip(gold_items, predictions):
        gold = item["gold"]
        if pred.solvable_by_ai.value == bool(gold["solvable_by_ai"]):
            solv_matches += 1

        # Positive for clarity_f1 is an UNCLEAR ticket (is_clear == False)
        clarity_true.append(not bool(gold["is_clear"]))
        clarity_pred.append(not pred.clarity.is_clear)

        # Positive for technical_routing_f1 is requires_technical_team == True
        tech_true.append(bool(gold["requires_technical_team"]))
        tech_pred.append(pred.requires_technical_team)

        relevant_ids = set(gold.get("relevant_source_ids") or [])
        if relevant_ids:
            citation_eligible += 1
            pred_ids = {c.id for c in pred.citations}
            if relevant_ids.intersection(pred_ids):
                citation_hits += 1

        total_cost += pred.telemetry.cost_usd

    return {
        "solvability_accuracy": round(solv_matches / n, 4),
        "clarity_f1": compute_f1(clarity_true, clarity_pred),
        "technical_routing_f1": compute_f1(tech_true, tech_pred),
        "citation_hit_rate": round(citation_hits / citation_eligible, 4) if citation_eligible > 0 else 0.0,
        "avg_cost_usd_per_ticket": round(total_cost / n, 4),
    }


def run_evaluation(
    gold_path: Path,
    out_path: Path,
    analyzer: TicketAnalyzer,
    candidate_name: str | None = None,
    pred_out_path: Path | None = None,
) -> dict[str, Any]:
    """Run analyzer on all gold inputs and write metrics.json (and optional predictions JSONL)."""
    gold_items = json.loads(gold_path.read_text(encoding="utf-8"))
    predictions: list[PredictionOutput] = []
    total = len(gold_items)
    for idx, item in enumerate(gold_items, start=1):
        ticket = TicketInput.model_validate(item["input"])
        pred = analyzer.analyze(ticket)
        predictions.append(pred)
        print(
            f"[{idx}/{total}] {ticket.ticket_id} -> module={pred.classification.module} "
            f"vis={pred.visibility} ({pred.telemetry.latency_ms}ms)",
            file=sys.stderr,
        )

    if pred_out_path is not None:
        pred_out_path.parent.mkdir(parents=True, exist_ok=True)
        with pred_out_path.open("w", encoding="utf-8") as fout:
            for pred in predictions:
                fout.write(pred.model_dump_json() + "\n")

    metrics = calculate_metrics(gold_items, predictions)

    report = {
        "schema_version": "1.0",
        "candidate_name": candidate_name or os.getenv("CANDIDATE_NAME", "Candidate"),
        "dataset": gold_path.name,
        "n_tickets": len(gold_items),
        "metrics": metrics,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
