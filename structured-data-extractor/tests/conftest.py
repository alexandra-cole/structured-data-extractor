"""Shared fixtures. All LLM calls are mocked, so the suite runs offline with no API key."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from src.extractor import SchemaExtractor
from src.fallback import DeadLetterQueue

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

GOLDEN_PAYLOAD: dict[str, Any] = {
    "invoice_number": "INV-2024-0042",
    "vendor_name": "Acme Office Supply Co.",
    "invoice_date": "2024-09-15",
    "currency": "USD",
    "line_items": [
        {"description": "A4 Copy Paper (box)", "quantity": 20, "unit_price": 6.50, "line_total": 130.00},
        {"description": "Laser Toner Cartridge", "quantity": 2, "unit_price": 89.99, "line_total": 179.98},
    ],
    "subtotal": 309.98,
    "tax_amount": 31.00,
    "tax_rate_percent": 10,
    "total_amount": 340.98,
}


class ScriptedLLM:
    """Fake LLM that returns pre-scripted responses in order and records prompts."""

    name = "scripted"

    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append(user)
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt if isinstance(nxt, str) else json.dumps(nxt)


@pytest.fixture
def golden() -> dict[str, Any]:
    return copy.deepcopy(GOLDEN_PAYLOAD)


@pytest.fixture
def dlq(tmp_path: Path) -> DeadLetterQueue:
    return DeadLetterQueue(tmp_path / "dlq.jsonl")


@pytest.fixture
def make_extractor(dlq: DeadLetterQueue):
    def _make(responses: list[Any]) -> tuple[SchemaExtractor, ScriptedLLM]:
        llm = ScriptedLLM(responses)
        return SchemaExtractor(llm, dlq=dlq, backoff_base=0), llm

    return _make
