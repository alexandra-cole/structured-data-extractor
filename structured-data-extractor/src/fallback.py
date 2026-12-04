"""
fallback.py: self-healing helpers for Stage 2 and Stage 3.

Stage 2 (reflection): turn a Pydantic ``ValidationError`` into a precise
"error diff" and build a *compact* corrective prompt. The prompt carries only the
document lines relevant to the failing fields, not the whole multi-page document,
so retries stay cheap (see ai_prompt_log.md, finding #2).

Stage 3 (heuristic + DLQ): try ``json_repair`` on the last raw output and run it
through the *same* strict validation. If that still fails, the payload goes
to an append-only JSONL dead-letter queue for human review. Nothing is silently
coerced into a half-empty object (finding #3).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

try:  # json_repair is a declared dependency; the fallback keeps tests importable.
    from json_repair import repair_json as _repair_json
except ImportError:  # pragma: no cover - exercised only without the package
    _repair_json = None

DEFAULT_DLQ_PATH = Path(os.getenv("DLQ_PATH", "dlq/dead_letter_queue.jsonl"))
MAX_CONTEXT_CHARS = int(os.getenv("REFLECTION_CONTEXT_CHARS", "2500"))

# --------------------------------------------------------------------------- #
# Error formatting
# --------------------------------------------------------------------------- #


def format_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Flatten a ValidationError into ``{loc, msg, type, input}`` rows."""
    rows = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
        raw_input = err.get("input")
        try:
            shown = json.dumps(raw_input, default=str)
        except (TypeError, ValueError):
            shown = repr(raw_input)
        if len(shown) > 160:
            shown = shown[:157] + "..."
        rows.append({"loc": loc, "msg": err.get("msg", ""), "type": err.get("type", ""), "input": shown})
    return rows


def errors_as_text(rows: list[dict[str, Any]]) -> str:
    return "\n".join(f"- {r['loc']}: {r['msg']} (got {r['input']})" for r in rows)


# --------------------------------------------------------------------------- #
# Relevant-context windowing (anti token-bloat)
# --------------------------------------------------------------------------- #

_MONEY_LINE = re.compile(r"\d[\d.,]*[.,]\d{2}\b|[$€£]")
_FIELD_HINTS: dict[str, re.Pattern[str]] = {
    "invoice_date": re.compile(
        r"(?i)\bdate|dated|issued|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\d{1,4}[./-]\d{1,2}[./-]\d{1,4}"
    ),
    "invoice_number": re.compile(r"(?i)invoice|\binv\b|rechnung|\bno\.|#|number"),
    "vendor_name": re.compile(r"(?i)\bfrom\b|vendor|seller|supplier|gmbh|inc\b|llc|ltd|corp|co\."),
    "currency": re.compile(r"(?i)[$€£]|\b(usd|eur|gbp|dollar|euro|pound)s?\b"),
}


def _hint_for(loc: str) -> Optional[re.Pattern[str]]:
    root = loc.split(".")[0]
    if root in _FIELD_HINTS:
        return _FIELD_HINTS[root]
    # line_items.*, subtotal, tax_*, total_amount, and root-level reconciliation
    # errors all depend on the numeric lines of the document.
    return _MONEY_LINE


def relevant_context(document: str, error_rows: list[dict[str, Any]], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Return only the document lines that relate to the failing fields.

    Falls back to the head of the document if nothing matches. The output is
    hard-capped at ``max_chars`` regardless of document length.
    """
    lines = [ln.rstrip() for ln in document.splitlines() if ln.strip()]
    patterns = {p for r in error_rows if (p := _hint_for(r["loc"])) is not None}
    # The vendor/invoice header is nearly always in the first lines; keep a few
    # of them as anchoring context.
    keep = set(range(min(4, len(lines))))
    for i, ln in enumerate(lines):
        if any(p.search(ln) for p in patterns):
            keep.add(i)

    out: list[str] = []
    last = -2
    for i in sorted(keep):
        if i != last + 1 and out:
            out.append("[...]")
        out.append(lines[i])
        last = i
    snippet = "\n".join(out) if out else document
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 15].rstrip() + "\n[...truncated]"
    return snippet


# --------------------------------------------------------------------------- #
# Stage 2 – reflection prompt
# --------------------------------------------------------------------------- #


def build_reflection_prompt(
    document: str,
    previous_output: Optional[str],
    error_rows: list[dict[str, Any]],
    attempt: int,
) -> str:
    """Corrective re-prompt = relevant snippet + previous JSON + exact error diff."""
    snippet = relevant_context(document, error_rows)
    prev = (previous_output or "<no parseable output>").strip()
    if len(prev) > 4000:
        prev = prev[:4000] + "\n[...truncated]"
    return (
        f"REFLECTION RETRY (attempt {attempt}). Your previous JSON failed strict schema "
        "validation. Fix ONLY the fields listed below, keep every valid field unchanged, "
        "and do not invent values that are not in the source.\n\n"
        "## Validation errors (field path -> problem)\n"
        f"{errors_as_text(error_rows)}\n\n"
        "## Your previous output\n"
        f"{prev}\n\n"
        "## Relevant source excerpt (only the lines related to the errors)\n"
        f"{snippet}\n\n"
        "Rules: invoice_date must be ISO-8601 YYYY-MM-DD; monetary values are plain "
        "numbers (no symbols or thousands separators); currency is one of USD, EUR, GBP; "
        "line_total = quantity x unit_price; subtotal = sum of line_total; "
        "total_amount = subtotal + tax_amount (tolerance 0.02).\n"
        "Return the complete corrected JSON object only."
    )


def backoff_delay(attempt: int, base: float = 0.5, cap: float = 8.0) -> float:
    """Exponential backoff with full jitter. ``attempt`` is 1-based."""
    if base <= 0:
        return 0.0
    return random.uniform(0, min(cap, base * (2 ** (attempt - 1))))


# --------------------------------------------------------------------------- #
# Stage 3 – heuristic repair
# --------------------------------------------------------------------------- #

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def strip_code_fences(text: str) -> str:
    return _FENCE_RE.sub("", text.strip())


def _minimal_repair(text: str) -> str:
    """Tiny stand-in used only if json_repair is not installed."""
    s = text[text.find("{"):] if "{" in text else text
    s = re.sub(r",\s*([}\]])", r"\1", s)
    if s.count('"') % 2:
        s += '"'
    s = re.sub(r",\s*$", "", s.rstrip())
    stack = []
    for ch in s:
        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return s + "".join(reversed(stack))


def heuristic_repair(raw: Optional[str]) -> Optional[dict[str, Any]]:
    """Best-effort syntactic repair of malformed JSON. Returns a dict or None.

    This only fixes *syntax* (fences, trailing commas, truncation). It never
    invents business values; the caller still runs full schema validation.
    """
    if not raw or not raw.strip():
        return None
    text = strip_code_fences(raw)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        try:
            if _repair_json is not None:
                obj = _repair_json(text, return_objects=True)
            else:
                obj = json.loads(_minimal_repair(text))
        except Exception:  # noqa: BLE001 - repair is best effort by design
            return None
    return obj if isinstance(obj, dict) and obj else None


# --------------------------------------------------------------------------- #
# Dead-letter queue
# --------------------------------------------------------------------------- #


class DeadLetterQueue:
    """Append-only JSONL sink for irrecoverable extractions (thread-safe)."""

    _lock = threading.Lock()

    def __init__(self, path: Path | str = DEFAULT_DLQ_PATH):
        self.path = Path(path)

    def record(
        self,
        document: str,
        raw_outputs: list[Optional[str]],
        error_log: list[str],
        best_effort_payload: Optional[dict[str, Any]] = None,
        reason: str = "MAX_RETRIES_EXCEEDED",
    ) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "dlq_id": hashlib.sha256(
                (document + datetime.now(timezone.utc).isoformat()).encode()
            ).hexdigest()[:12],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "DLQ_FAILED",
            "needs_human_review": True,
            "reason": reason,
            "document_sha256": hashlib.sha256(document.encode()).hexdigest(),
            "document_preview": document[:500],
            "raw_llm_outputs": raw_outputs,
            "error_log": error_log,
            # Kept for a human reviewer only; never returned as validated data.
            "best_effort_payload": best_effort_payload,
        }
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return str(self.path)

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows
