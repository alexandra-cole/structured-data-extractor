"""Tests simulating validation failures, reflection retries, heuristic repair and DLQ routing."""

from __future__ import annotations

import json

from src.extractor import FaultInjectingClient, SchemaExtractor

from .conftest import SAMPLES, ScriptedLLM

LONG_DOC = (SAMPLES / "invoice_golden.pdf").name + "\n" + ("Boilerplate terms and conditions. " * 600)


# --------------------------------------------------------------------------- #
# Test 4 – Reflection loop success
# --------------------------------------------------------------------------- #
def test_reflection_heals_malformed_date_on_attempt_2(make_extractor, golden):
    broken = dict(golden, invoice_date="31st of Feb, 2024", currency=None)
    extractor, llm = make_extractor([broken, golden])

    result = extractor.extract_with_retry("Invoice Date: 2024-09-15\nTotal Due: 340.98 USD", max_retries=3)

    assert result.execution_status == "REPAIRED_VIA_REFLECTION"
    assert result.attempts_used == 2
    assert result.validated_data.invoice_date.isoformat() == "2024-09-15"
    # The corrective prompt must carry the exact field-level error diff.
    reflection_prompt = llm.prompts[1]
    assert "REFLECTION RETRY (attempt 2)" in reflection_prompt
    assert "invoice_date:" in reflection_prompt and "31st of Feb, 2024" in reflection_prompt
    assert "currency:" in reflection_prompt
    assert result.attempts[1].stage == "STAGE_2_REFLECTION"


def test_reflection_prompt_does_not_resend_whole_document(make_extractor, golden):
    """Anti token-bloat: retries carry a capped, relevant snippet, not the full doc."""
    broken = dict(golden, total_amount=999.99)
    extractor, llm = make_extractor([broken, golden])
    result = extractor.extract_with_retry(LONG_DOC)

    assert result.execution_status == "REPAIRED_VIA_REFLECTION"
    assert len(llm.prompts[0]) > 15_000
    assert len(llm.prompts[1]) < 6_000
    assert result.attempts[1].prompt_chars < result.attempts[0].prompt_chars / 3


def test_fault_injection_client_heals_via_reflection(dlq, golden):
    inner = ScriptedLLM([golden, golden])
    llm = FaultInjectingClient(inner, "line_item_mismatch")
    result = SchemaExtractor(llm, dlq=dlq, backoff_base=0).extract_with_retry("doc")
    assert result.execution_status == "REPAIRED_VIA_REFLECTION"
    assert result.attempts[0].fault_injected == "line_item_mismatch"
    assert "Reconciliation failed" in result.attempts[0].validation_errors[0]["msg"]


# --------------------------------------------------------------------------- #
# Test 5 – DLQ routing on hard failures
# --------------------------------------------------------------------------- #
def test_irrecoverable_payload_routes_to_dlq_without_crashing(make_extractor, dlq):
    nonsense = "I'm sorry, I cannot find an invoice in this text."
    extractor, llm = make_extractor([nonsense, nonsense, nonsense])

    text = (SAMPLES / "corrupted_scan.txt").read_text()
    result = extractor.extract_with_retry(text, max_retries=3)

    assert result.execution_status == "DLQ_FAILED"
    assert result.validated_data is None          # never a half-empty object
    assert result.attempts_used == 3              # deterministic retry bound
    assert len(llm.prompts) == 3
    assert result.attempts[-1].stage == "STAGE_3_HEURISTIC"
    entries = dlq.read_all()
    assert len(entries) == 1
    assert entries[0]["status"] == "DLQ_FAILED" and entries[0]["needs_human_review"] is True
    assert entries[0]["raw_llm_outputs"] == [nonsense] * 3
    assert result.dlq_path == str(dlq.path)


def test_llm_exceptions_are_contained_and_dlq_recorded(make_extractor, dlq):
    extractor, _ = make_extractor([TimeoutError("upstream timeout")] * 3)
    result = extractor.extract_with_retry("anything", max_retries=3)
    assert result.execution_status == "DLQ_FAILED"
    assert any("TimeoutError" in line for line in result.error_log)
    assert len(dlq.read_all()) == 1


def test_reflection_disabled_goes_straight_to_stage_3(make_extractor, golden):
    broken = dict(golden, invoice_date="31st of Feb, 2024")
    extractor, llm = make_extractor([broken])
    result = extractor.extract_with_retry("doc", enable_reflection=False)
    assert len(llm.prompts) == 1
    assert result.execution_status == "DLQ_FAILED"


def test_heuristic_repair_rescues_truncated_json(make_extractor, golden):
    truncated = "```json\n" + json.dumps(golden)[:-1] + ",\n"   # fenced, trailing comma, missing brace
    extractor, _ = make_extractor([truncated])
    result = extractor.extract_with_retry("doc", enable_reflection=False)
    assert result.execution_status == "REPAIRED_VIA_HEURISTIC"
    assert result.validated_data.total_amount == 340.98


def test_irrecoverable_fault_needs_no_api_key(dlq):
    llm = FaultInjectingClient(None, "irrecoverable")
    result = SchemaExtractor(llm, dlq=dlq, backoff_base=0).extract_with_retry("doc", max_retries=3)
    assert result.execution_status == "DLQ_FAILED"
    assert llm.calls == 3
