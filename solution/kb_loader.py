"""Knowledge-base loader and deterministic index builder."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from solution.config import DEFAULT_INDEX_PATH, MODULE_NOTE_IDS, MODULES_DIR

ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{2,8}(?:-[0-9]{2,5})?\b")
CONFIG_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9_]{3,}\b")


def extract_error_codes(text: str) -> list[str]:
    """Extract ERP error/hotfix codes such as FIN-AP-217 or INV-VAL-900."""
    return sorted(set(ERROR_CODE_RE.findall(text or "")))


def extract_config_keys(text: str) -> list[str]:
    """Extract uppercase config/lock identifiers such as VAL_LOCK or SO_SAVE_REQUEST."""
    return sorted(set(CONFIG_KEY_RE.findall(text or "")))


@dataclass
class KBDocument:
    """Normalized representation of a past ticket or module note."""

    doc_id: str
    source_type: Literal["ticket", "module_note"]
    module: str
    title: str
    searchable_text: str
    root_cause: str
    solution: str
    resolution_steps: list[str]
    resolved_by_role: str
    error_codes: list[str]
    config_keys: list[str]


def load_past_tickets(tickets_path: Path) -> list[KBDocument]:
    """Load and normalize past_tickets.json into KBDocument objects."""
    raw = json.loads(tickets_path.read_text(encoding="utf-8"))
    docs: list[KBDocument] = []
    for item in raw:
        combined = " ".join(
            part
            for part in [
                item.get("subject", ""),
                item.get("description", ""),
                item.get("attachments_text") or "",
                item.get("root_cause", ""),
                item.get("solution", ""),
                " ".join(item.get("resolution_steps") or []),
            ]
            if part
        )
        codes = sorted(set((item.get("error_codes") or []) + extract_error_codes(combined)))
        configs = sorted(set((item.get("config_keys") or []) + extract_config_keys(combined)))

        docs.append(
            KBDocument(
                doc_id=item["ticket_id"],
                source_type="ticket",
                module=item.get("module") or "other",
                title=item.get("subject", ""),
                searchable_text=combined,
                root_cause=item.get("root_cause", ""),
                solution=item.get("solution", ""),
                resolution_steps=item.get("resolution_steps") or [],
                resolved_by_role=item.get("resolved_by_role") or "support",
                error_codes=codes,
                config_keys=configs,
            )
        )
    return docs


def load_module_notes(modules_dir: Path = MODULES_DIR) -> list[KBDocument]:
    """Load and normalize data/modules/*.txt into KBDocument objects."""
    docs: list[KBDocument] = []
    if not modules_dir.exists():
        return docs

    for path in sorted(modules_dir.glob("*.txt")):
        module_name = path.stem.lower()
        doc_id = MODULE_NOTE_IDS.get(module_name, f"MOD-{module_name.upper()}")
        content = path.read_text(encoding="utf-8").strip()
        docs.append(
            KBDocument(
                doc_id=doc_id,
                source_type="module_note",
                module=module_name,
                title=f"{module_name} module support notes",
                searchable_text=content,
                root_cause="",
                solution=content,
                resolution_steps=[],
                resolved_by_role="functional",
                error_codes=extract_error_codes(content),
                config_keys=extract_config_keys(content),
            )
        )
    return docs


def build_and_save_index(
    tickets_path: Path,
    modules_dir: Path = MODULES_DIR,
    index_path: Path = DEFAULT_INDEX_PATH,
) -> list[KBDocument]:
    """Build deterministic KB index JSON and save it to disk."""
    docs = load_past_tickets(tickets_path) + load_module_notes(modules_dir)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(d) for d in docs]
    index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return docs


def load_index(index_path: Path = DEFAULT_INDEX_PATH) -> list[KBDocument]:
    """Load KB index from disk, building it from default data if missing."""
    if not index_path.exists():
        default_tickets = Path(__file__).resolve().parents[1] / "data" / "tickets" / "past_tickets.json"
        return build_and_save_index(default_tickets, MODULES_DIR, index_path)
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    return [KBDocument(**item) for item in raw]
