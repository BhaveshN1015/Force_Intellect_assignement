"""Role-based access control (R5) for viewing ticket predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

RoleType = Literal["client", "support", "functional", "developer"]


def render_ticket_view(
    prediction: dict[str, Any],
    role: RoleType,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    """Return only the fields a given viewer is permitted to see (R5)."""
    is_assigned_dev = (
        role == "developer"
        and bool(user and user.strip())
        and bool(assigned_to and assigned_to.strip())
        and user.strip() == assigned_to.strip()
    )

    visibility = prediction.get("visibility")
    requires_tech = bool(prediction.get("requires_technical_team"))

    view: dict[str, Any] = {
        "ticket_id": prediction.get("ticket_id"),
        "viewer_role": role,
        "module": (prediction.get("classification") or {}).get("module"),
        "solvable_by_ai": (prediction.get("solvable_by_ai") or {}).get("value"),
        "clarity": prediction.get("clarity"),
        "visibility": visibility,
        "requires_technical_team": requires_tech,
        "confidence": prediction.get("confidence"),
    }

    if visibility == "manual":
        view["status_message"] = "This ticket has been routed to a human specialist for review."
        view["solution"] = None
        return view

    view["solution"] = prediction.get("solution")

    if requires_tech:
        if is_assigned_dev:
            view["technical_solution"] = prediction.get("technical_solution")
            view["citations"] = prediction.get("citations", [])
        elif role == "client":
            view["status_message"] = "This ticket has been escalated to the technical team."
        else:
            # support, functional, or an unassigned developer
            tech_sol = prediction.get("technical_solution") or {}
            components = tech_sol.get("affected_components") or []
            view["status_message"] = (
                "Technical issue: escalated to assigned developer."
                + (f" Affected components: {', '.join(components)}." if components else "")
            )
    else:
        view["citations"] = prediction.get("citations", [])

    return view


def load_prediction_by_id(predictions_path: Path, ticket_id: str) -> dict[str, Any]:
    """Find a single prediction record in a JSONL file by ticket_id."""
    with predictions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("ticket_id") == ticket_id:
                return obj
    raise KeyError(f"Ticket '{ticket_id}' not found in {predictions_path}")
