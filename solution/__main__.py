"""CLI entry point for `python -m solution <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from solution.analyzer import TicketAnalyzer
from solution.config import DEFAULT_INDEX_PATH, MODULES_DIR
from solution.evaluator import run_evaluation
from solution.kb_loader import build_and_save_index, load_index
from solution.schemas import TicketInput
from solution.viewer import load_prediction_by_id, render_ticket_view


def cmd_index(args: argparse.Namespace) -> None:
    docs = build_and_save_index(Path(args.tickets), MODULES_DIR, DEFAULT_INDEX_PATH)
    print(f"Indexed {len(docs)} KB documents into {DEFAULT_INDEX_PATH}")


def cmd_predict(args: argparse.Namespace) -> None:
    docs = load_index(DEFAULT_INDEX_PATH)
    analyzer = TicketAnalyzer(docs)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            ticket = TicketInput.model_validate_json(line)
            pred = analyzer.analyze(ticket)
            fout.write(pred.model_dump_json() + "\n")
            count += 1
    print(f"Wrote {count} predictions to {out_path}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    docs = load_index(DEFAULT_INDEX_PATH)
    analyzer = TicketAnalyzer(docs)
    pred_out = Path(args.pred_out) if args.pred_out else None
    report = run_evaluation(Path(args.gold), Path(args.out), analyzer, pred_out_path=pred_out)
    print(json.dumps(report, indent=2))


def cmd_view(args: argparse.Namespace) -> None:
    pred = load_prediction_by_id(Path(args.predictions), args.ticket_id)
    view = render_ticket_view(pred, role=args.role, user=args.user, assigned_to=args.assigned_to)
    print(json.dumps(view, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m solution", description="AI Support Ticket Assistant CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Build the local knowledge-base index")
    p_idx.add_argument("--tickets", required=True, help="Path to past_tickets.json")
    p_idx.set_defaults(func=cmd_index)

    p_pred = sub.add_parser("predict", help="Analyze tickets from JSONL and write predictions JSONL")
    p_pred.add_argument("--input", required=True, help="Input tickets JSONL file")
    p_pred.add_argument("--output", required=True, help="Output predictions JSONL file")
    p_pred.set_defaults(func=cmd_predict)

    p_eval = sub.add_parser("evaluate", help="Evaluate on gold dataset and write metrics.json")
    p_eval.add_argument("--gold", required=True, help="Path to practice_tickets.json")
    p_eval.add_argument("--out", required=True, help="Output metrics.json path")
    p_eval.add_argument("--pred-out", default=None, help="Optional: also save predictions JSONL from this exact run")
    p_eval.set_defaults(func=cmd_evaluate)

    p_view = sub.add_parser("view", help="View one ticket prediction with role-based access control")
    p_view.add_argument("--predictions", required=True, help="Predictions JSONL file")
    p_view.add_argument("--ticket-id", required=True, help="Ticket ID to view")
    p_view.add_argument("--role", required=True, choices=["client", "support", "functional", "developer"])
    p_view.add_argument("--user", default=None, help="Viewer user ID (for developer role)")
    p_view.add_argument("--assigned-to", default=None, help="Assigned developer ID")
    p_view.set_defaults(func=cmd_view)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
