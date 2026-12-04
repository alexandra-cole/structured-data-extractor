"""
extractor.py: document ingestion and the 3-stage extraction engine.

    raw file ──► text pre-processing ──► Stage 1: constrained decoding (OpenAI
    Structured Outputs, strict JSON schema) ──► Pydantic gate
        pass ──► SUCCESS
        fail ──► Stage 2: reflection loop (error diff + relevant snippet,
                 exponential backoff, bounded attempts)
                 still failing ──► Stage 3: json_repair + re-validate
                                   still failing ──► Dead-Letter Queue

``max_retries`` is the total LLM-call budget: ``max_retries=3`` means
1 initial attempt + up to 2 reflection retries. Stage 3 makes no LLM call.
"""

from __future__ import annotations

import copy
import io
import json
import os
import re
import time
from typing import Any, Callable, Optional, Protocol

from pydantic import ValidationError

from src.fallback import (
    DeadLetterQueue,
    backoff_delay,
    build_reflection_prompt,
    format_validation_errors,
    heuristic_repair,
    strip_code_fences,
)
from src.schemas import AttemptRecord, ExtractionResult, InvoiceExtraction

EventCallback = Callable[[str], None]

# --------------------------------------------------------------------------- #
# Document ingestion
# --------------------------------------------------------------------------- #

MAX_DOCUMENT_CHARS = int(os.getenv("MAX_DOCUMENT_CHARS", "24000"))


def _clean_text(text: str) -> str:
    text = text.replace(" ", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return _clean_text("\n\n".join(pages))


def html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "head", "iframe"]):
        tag.decompose()
    # Keep table rows on one line so "description | qty | price | total" stays together.
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        tr.replace_with(soup.new_string(" | ".join(cells) + "\n"))
    return _clean_text(soup.get_text("\n"))


def load_document(filename: str, data: bytes) -> str:
    """Dispatch on extension and return cleaned plain text."""
    name = filename.lower()
    if name.endswith(".pdf"):
        text = pdf_to_text(data)
    elif name.endswith((".html", ".htm")):
        text = html_to_text(data.decode("utf-8", errors="replace"))
    else:
        raw = data.decode("utf-8", errors="replace")
        text = html_to_text(raw) if re.search(r"<\s*(html|body|table|div)\b", raw, re.I) else _clean_text(raw)
    if not text.strip():
        raise ValueError(f"No extractable text in {filename!r} (scanned image without OCR?)")
    return text


# --------------------------------------------------------------------------- #
# LLM clients
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """You are a precise invoice data-extraction engine.
Extract exactly ONE invoice from the user's document into the JSON schema provided.
Rules:
- Copy values from the document; never invent line items, discounts or fees.
- invoice_date: ISO-8601 YYYY-MM-DD.
- currency: ISO-4217 code, one of USD, EUR, GBP.
- Monetary fields are plain numbers with 2 decimals (no symbols, no thousands separators).
- quantity is a positive integer.
- subtotal = sum of line_total; total_amount = subtotal + tax_amount.
- tax_rate_percent: the stated tax/VAT percentage, or null if none is stated.
- Ignore payment history, previous balances and offered-but-unapplied discounts."""

# Wire schema for OpenAI Structured Outputs (strict mode needs every key
# required and additionalProperties=false). Dates and enums stay as strings
# here; Pydantic is the single source of truth for semantic validation.
WIRE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "invoice_number": {"type": "string"},
        "vendor_name": {"type": "string"},
        "invoice_date": {"type": "string", "description": "YYYY-MM-DD"},
        "currency": {"type": "string", "description": "USD, EUR or GBP"},
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "description": {"type": "string"},
                    "quantity": {"type": "integer"},
                    "unit_price": {"type": "number"},
                    "line_total": {"type": "number"},
                },
                "required": ["description", "quantity", "unit_price", "line_total"],
            },
        },
        "subtotal": {"type": "number"},
        "tax_amount": {"type": "number"},
        "tax_rate_percent": {"type": ["number", "null"]},
        "total_amount": {"type": "number"},
    },
    "required": [
        "invoice_number", "vendor_name", "invoice_date", "currency", "line_items",
        "subtotal", "tax_amount", "tax_rate_percent", "total_amount",
    ],
}


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - protocol
        ...


class OpenAIStructuredClient:
    """Stage 1 decoder: OpenAI Structured Outputs (token-level constrained JSON).

    Falls back to JSON mode if the chosen model does not support json_schema.
    """

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None, timeout: float = 60.0):
        from openai import OpenAI  # imported lazily so tests run without the SDK

        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.name = f"openai:{self.model}"
        self._client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), timeout=timeout)
        self._use_schema = True

    def complete(self, system: str, user: str) -> str:
        from openai import BadRequestError

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self._use_schema:
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": "invoice_extraction", "strict": True, "schema": WIRE_SCHEMA},
                    },
                )
                return resp.choices[0].message.content or ""
            except BadRequestError:
                self._use_schema = False  # model lacks json_schema support → JSON mode
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": system + "\n\nJSON schema:\n" + json.dumps(WIRE_SCHEMA)},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""


# --------------------------------------------------------------------------- #
# Fault injection (demo + tests): corrupts model output so the recovery path
# can be shown on demand. Clearly labelled in the UI and the audit trail.
# --------------------------------------------------------------------------- #

FAULTS = {
    "none": "No fault injection",
    "malformed_date": "Attempt 1: invoice_date -> '31st of Feb, 2024'",
    "line_item_mismatch": "Attempt 1: total_amount inflated by 10%",
    "invalid_currency": "Attempt 1: currency -> 'DOLLARZ'",
    "irrecoverable": "Every attempt: truncated garbage (forces DLQ)",
}


class FaultInjectingClient:
    def __init__(self, inner: Optional[LLMClient], fault: str):
        if fault not in FAULTS:
            raise ValueError(f"Unknown fault {fault!r}")
        self.inner = inner
        self.fault = fault
        self.calls = 0
        self.name = f"{getattr(inner, 'name', 'none')}+fault:{fault}"
        self.last_fault: Optional[str] = None

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        self.last_fault = None
        if self.fault == "irrecoverable":
            self.last_fault = "irrecoverable"
            return '{"invoice_number": "???", "vendor_name": "", "line_items": [{"description": "lorem ip'
        if self.inner is None:
            raise RuntimeError("No LLM client configured (set OPENAI_API_KEY)")
        out = self.inner.complete(system, user)
        if self.calls == 1 and self.fault != "none":
            try:
                data = json.loads(strip_code_fences(out))
            except json.JSONDecodeError:
                return out
            data = copy.deepcopy(data)
            if self.fault == "malformed_date":
                data["invoice_date"] = "31st of Feb, 2024"
            elif self.fault == "line_item_mismatch":
                try:
                    data["total_amount"] = round(float(data.get("total_amount") or 0) * 1.10, 2)
                except (TypeError, ValueError):
                    data["total_amount"] = 999999.99
            elif self.fault == "invalid_currency":
                data["currency"] = "DOLLARZ"
            self.last_fault = self.fault
            return json.dumps(data)
        return out


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


class SchemaExtractor:
    def __init__(
        self,
        llm: LLMClient,
        dlq: Optional[DeadLetterQueue] = None,
        backoff_base: float = float(os.getenv("BACKOFF_BASE_SECONDS", "0.5")),
    ):
        self.llm = llm
        self.dlq = dlq or DeadLetterQueue()
        self.backoff_base = backoff_base

    def _validate(self, raw: Optional[str]) -> tuple[Optional[InvoiceExtraction], list[dict[str, Any]]]:
        """Parse + validate. Returns (model, []) or (None, error_rows)."""
        if raw is None:
            return None, [{"loc": "<llm>", "msg": "No response from model", "type": "llm_error", "input": "null"}]
        try:
            data = json.loads(strip_code_fences(raw))
        except json.JSONDecodeError as exc:
            return None, [{"loc": "<json>", "msg": f"Malformed JSON: {exc.msg} at pos {exc.pos}",
                           "type": "json_invalid", "input": json.dumps(raw[:120])}]
        try:
            return InvoiceExtraction.model_validate(data), []
        except ValidationError as exc:
            return None, format_validation_errors(exc)

    def extract_with_retry(
        self,
        raw_text: str,
        max_retries: int = 3,
        enable_reflection: bool = True,
        on_event: Optional[EventCallback] = None,
    ) -> ExtractionResult:
        emit = on_event or (lambda _msg: None)
        started = time.perf_counter()
        document = raw_text[:MAX_DOCUMENT_CHARS]
        max_attempts = max(1, max_retries) if enable_reflection else 1

        attempts: list[AttemptRecord] = []
        error_log: list[str] = []
        raw_outputs: list[Optional[str]] = []
        last_raw: Optional[str] = None
        last_errors: list[dict[str, Any]] = []

        for attempt in range(1, max_attempts + 1):
            stage = "STAGE_1_CONSTRAINED" if attempt == 1 else "STAGE_2_REFLECTION"
            if attempt == 1:
                prompt = f"Extract the invoice from this document:\n\n{document}"
            else:
                delay = backoff_delay(attempt - 1, self.backoff_base)
                emit(f"Backoff {delay:.2f}s before reflection retry {attempt}")
                time.sleep(delay)
                prompt = build_reflection_prompt(document, last_raw, last_errors, attempt)

            emit(f"Attempt {attempt}/{max_attempts} · {stage} · sending {len(prompt):,} chars")
            t0 = time.perf_counter()
            raw: Optional[str] = None
            try:
                raw = self.llm.complete(SYSTEM_PROMPT, prompt)
            except Exception as exc:  # network/auth/rate-limit: never crash the worker
                error_log.append(f"[attempt {attempt}] LLM call failed: {type(exc).__name__}: {exc}")
                emit(f"LLM call failed: {type(exc).__name__}")
            model, errors = self._validate(raw)
            record = AttemptRecord(
                attempt=attempt,
                stage=stage,
                prompt_dispatched=prompt,
                prompt_chars=len(prompt),
                raw_output=raw,
                validation_errors=errors,
                fault_injected=getattr(self.llm, "last_fault", None),
                passed=model is not None,
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
            attempts.append(record)
            raw_outputs.append(raw)

            if model is not None:
                status = "SUCCESS" if attempt == 1 else "REPAIRED_VIA_REFLECTION"
                emit(f"✅ Validation passed on attempt {attempt} → {status}")
                return ExtractionResult(
                    validated_data=model,
                    attempts_used=attempt,
                    error_log=error_log,
                    execution_status=status,
                    attempts=attempts,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )

            for e in errors:
                error_log.append(f"[attempt {attempt}] {e['loc']}: {e['msg']}")
            emit(f"❌ {len(errors)} validation error(s) on attempt {attempt}")
            if raw is not None:
                last_raw = raw
            last_errors = errors

        # ---- Stage 3: heuristic repair, then DLQ ----------------------------- #
        emit("Stage 3: heuristic json_repair on last output")
        t0 = time.perf_counter()
        repaired = heuristic_repair(last_raw)
        stage3_errors: list[dict[str, Any]] = []
        if repaired is not None:
            try:
                model = InvoiceExtraction.model_validate(repaired)
            except ValidationError as exc:
                model, stage3_errors = None, format_validation_errors(exc)
        else:
            model = None
            stage3_errors = [{"loc": "<json>", "msg": "json_repair could not recover an object",
                              "type": "repair_failed", "input": "null"}]
        attempts.append(
            AttemptRecord(
                attempt=len(attempts) + 1,
                stage="STAGE_3_HEURISTIC",
                raw_output=json.dumps(repaired) if repaired is not None else None,
                validation_errors=stage3_errors,
                passed=model is not None,
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
        )
        if model is not None:
            emit("✅ Rescued by heuristic repair → REPAIRED_VIA_HEURISTIC")
            return ExtractionResult(
                validated_data=model,
                attempts_used=len(raw_outputs),
                error_log=error_log + ["[stage 3] json_repair produced a fully valid object"],
                execution_status="REPAIRED_VIA_HEURISTIC",
                attempts=attempts,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        for e in stage3_errors:
            error_log.append(f"[stage 3] {e['loc']}: {e['msg']}")
        dlq_path = self.dlq.record(document, raw_outputs, error_log, best_effort_payload=repaired)
        emit(f"🪦 Routed to dead-letter queue → {dlq_path}")
        return ExtractionResult(
            validated_data=None,
            attempts_used=len(raw_outputs),
            error_log=error_log,
            execution_status="DLQ_FAILED",
            attempts=attempts,
            dlq_path=dlq_path,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )


def extract_with_retry(raw_text: str, max_retries: int = 3, llm: Optional[LLMClient] = None, **kwargs: Any) -> ExtractionResult:
    """Functional entry point matching the assignment signature."""
    return SchemaExtractor(llm or OpenAIStructuredClient()).extract_with_retry(raw_text, max_retries=max_retries, **kwargs)
