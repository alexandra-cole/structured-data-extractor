"""Unit tests for ingestion, parsing and schema enforcement."""

from __future__ import annotations

import copy
from datetime import date

import pytest
from pydantic import ValidationError

from src.extractor import load_document
from src.schemas import InvoiceExtraction, LineItem, parse_flexible_date, parse_money

from .conftest import SAMPLES


# --------------------------------------------------------------------------- #
# Test 1 – Golden document extraction
# --------------------------------------------------------------------------- #
def test_golden_pdf_parses_on_first_attempt(make_extractor, golden):
    text = load_document("invoice_golden.pdf", (SAMPLES / "invoice_golden.pdf").read_bytes())
    assert "INV-2024-0042" in text  # real PDF ingestion via pypdf

    extractor, llm = make_extractor([golden])
    result = extractor.extract_with_retry(text)

    assert result.execution_status == "SUCCESS"
    assert result.attempts_used == 1
    assert result.error_log == []
    assert result.attempts[0].validation_errors == []
    assert result.validated_data.total_amount == 340.98
    assert result.validated_data.reconciliation()["balanced"] is True
    assert len(llm.prompts) == 1


# --------------------------------------------------------------------------- #
# Test 2 – Schema constraint assertions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_qty", [0, -3])
def test_non_positive_quantity_rejected(bad_qty):
    with pytest.raises(ValidationError) as exc:
        LineItem(description="Widget", quantity=bad_qty, unit_price=5, line_total=0)
    assert exc.value.errors()[0]["loc"] == ("quantity",)


def test_negative_total_rejected(golden):
    golden["total_amount"] = -340.98
    with pytest.raises(ValidationError) as exc:
        InvoiceExtraction.model_validate(golden)
    assert any(e["loc"] == ("total_amount",) for e in exc.value.errors())


def test_invalid_currency_and_extra_fields_rejected(golden):
    bad = copy.deepcopy(golden)
    bad["currency"] = "DOLLARZ"
    bad["discount"] = 10  # hallucinated field: extra="forbid"
    with pytest.raises(ValidationError) as exc:
        InvoiceExtraction.model_validate(bad)
    locs = {e["loc"][0] for e in exc.value.errors()}
    assert {"currency", "discount"} <= locs


# --------------------------------------------------------------------------- #
# Test 3 – Cross-field reconciliation
# --------------------------------------------------------------------------- #
def test_line_items_not_summing_to_total_fails(golden):
    golden["total_amount"] = 375.08  # +10%: no longer subtotal + tax
    with pytest.raises(ValidationError, match="Reconciliation failed"):
        InvoiceExtraction.model_validate(golden)


def test_line_total_must_equal_qty_times_price(golden):
    golden["line_items"][0]["line_total"] = 150.00
    with pytest.raises(ValidationError, match="line_total 150.00"):
        InvoiceExtraction.model_validate(golden)


def test_within_tolerance_is_accepted(golden):
    golden["total_amount"] = 341.00  # off by exactly 0.02
    assert InvoiceExtraction.model_validate(golden).total_amount == 341.00


# --------------------------------------------------------------------------- #
# Messy-format normalisation (date / money / currency pre-parsers)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("12th of Oct, 2024", date(2024, 10, 12)),
        ("3 November 2024", date(2024, 11, 3)),
        ("Sept 1st 2024", date(2024, 9, 1)),
        ("2024-10-12T00:00:00Z", date(2024, 10, 12)),
        ("12.10.2024", date(2024, 10, 12)),
    ],
)
def test_flexible_date_parser(raw, expected):
    assert parse_flexible_date(raw) == expected


def test_impossible_date_rejected():
    with pytest.raises(ValueError, match="Unrecognised or impossible date"):
        parse_flexible_date("31st of Feb, 2024")


@pytest.mark.parametrize(
    "raw, expected",
    [("$1,249.50", 1249.50), ("€ 1.249,50", 1249.50), ("(12.00)", -12.00), ("1,249", 1249.0), (149.0775, 149.08)],
)
def test_money_parser(raw, expected):
    assert parse_money(raw) == expected


def test_messy_strings_coerced_into_clean_record(golden):
    golden.update(
        invoice_number="Invoice No.: inv-2024-0042",
        invoice_date="15th of Sep, 2024",
        currency="$",
        subtotal="$309.98",
        total_amount="USD 340.98",
    )
    rec = InvoiceExtraction.model_validate(golden)
    dumped = rec.model_dump(mode="json")
    assert dumped["invoice_number"] == "INV-2024-0042"
    assert dumped["invoice_date"] == "2024-09-15"
    assert dumped["currency"] == "USD"
    assert dumped["total_amount"] == 340.98


def test_html_ingestion_strips_scripts_and_keeps_rows():
    text = load_document("vendor_contract.html", (SAMPLES / "vendor_contract.html").read_bytes())
    assert "gtag" not in text and "font-family" not in text
    assert "Annual SaaS licence – 25 seats | 25 | € 42,00 | € 1.050,00" in text
