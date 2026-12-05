"""
schemas.py: the data contract for the extraction pipeline.

Everything that leaves this pipeline must pass through these Pydantic v2 models.
The LLM is treated as an untrusted producer: it can hallucinate, omit keys or emit
"$1,249.50" where a float belongs. The models below are the gate that decides what
is allowed into downstream systems (ERP, accounting, SQL).

Design rules
------------
* Pydantic v2 only: ``@field_validator`` / ``@model_validator``, ``model_dump()``,
  ``ConfigDict``. No v1 ``@validator`` / ``.dict()`` / ``class Config``.
* Messy formats are normalised *deterministically* in ``mode="before"`` validators
  (currency symbols, thousands separators, ordinal dates) before type checks run,
  so we never depend on the LLM "remembering" to clean values.
* Cross-field arithmetic is checked in ``@model_validator(mode="after")`` with an
  explicit 0.02 tolerance, never with float equality.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

# Allowed rounding drift between computed and stated amounts (spec: 0.02).
MONEY_TOLERANCE = 0.02
# Tax amounts are rounded once on the document, so allow a slightly wider band
# when checking subtotal * rate == tax.
TAX_RATE_TOLERANCE = 0.05

Currency = Literal["USD", "EUR", "GBP"]

# --------------------------------------------------------------------------- #
# Deterministic pre-parsers (run BEFORE Pydantic's own type coercion)
# --------------------------------------------------------------------------- #

_ORDINAL_RE = re.compile(r"\b(\d{1,2})(st|nd|rd|th)\b", re.IGNORECASE)
_DATE_FORMATS = (
    "%Y-%m-%d",   # 2024-10-12  (ISO-8601, preferred)
    "%Y/%m/%d",   # 2024/10/12
    "%d %b %Y",   # 12 Oct 2024
    "%d %B %Y",   # 12 October 2024
    "%b %d %Y",   # Oct 12 2024
    "%B %d %Y",   # October 12 2024
    "%m/%d/%Y",   # 10/12/2024  (US convention; documented in README)
    "%d.%m.%Y",   # 12.10.2024  (DE/EU convention)
    "%Y%m%d",     # 20241012
)


def parse_flexible_date(value: Any) -> date:
    """Normalise human date strings to a ``datetime.date``.

    Handles ordinals and filler words that ``date.fromisoformat`` cannot,
    e.g. ``"12th of Oct, 2024"`` -> ``2024-10-12``. Raises ``ValueError`` with a
    precise message so the reflection loop can tell the LLM what went wrong.
    """
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invoice_date must be a non-empty date string, got {value!r}")

    cleaned = value.strip()
    # Drop a trailing ISO time component ("2024-10-12T00:00:00Z").
    cleaned = re.sub(r"T\d{2}:\d{2}.*$", "", cleaned)
    cleaned = _ORDINAL_RE.sub(r"\1", cleaned)              # 12th -> 12
    cleaned = re.sub(r"\bof\b", " ", cleaned, flags=re.I)  # "12 of Oct" -> "12 Oct"
    cleaned = re.sub(r"\bSept\b", "Sep", cleaned, flags=re.I)
    cleaned = cleaned.replace(",", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    raise ValueError(
        f"Unrecognised or impossible date {value!r}. "
        "Return invoice_date as a real calendar date in ISO-8601 (YYYY-MM-DD)."
    )


def parse_money(value: Any) -> float:
    """Turn ``"$1,249.50"``, ``"€ 1.249,50"``, ``"(12.00)"`` or ``1249.5`` into a
    float rounded to 2 decimal places (half-up, like an accountant would)."""
    if isinstance(value, bool):  # bool is an int subclass; never a valid amount
        raise ValueError("Boolean is not a monetary amount")
    if isinstance(value, (int, float, Decimal)):
        amount = Decimal(str(value))
    elif isinstance(value, str):
        s = value.strip()
        s = re.sub(r"(?i)\b(usd|eur|gbp|us)\b", "", s)
        s = re.sub(r"[$€£\s ]", "", s)
        negative = False
        if s.startswith("(") and s.endswith(")"):
            negative, s = True, s[1:-1]
        if s.startswith("-"):
            negative, s = True, s[1:]
        if not re.fullmatch(r"[\d.,]+", s or "x"):
            raise ValueError(f"Unparseable monetary value {value!r}")
        if "," in s and "." in s:
            # Whichever separator appears last is the decimal separator.
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")   # 1.249,50 (EU)
            else:
                s = s.replace(",", "")                     # 1,249.50 (US)
        elif "," in s:
            if re.fullmatch(r"\d{1,3}(,\d{3})+", s):
                s = s.replace(",", "")                     # 1,249 -> 1249
            else:
                s = s.replace(",", ".")                    # 12,50 -> 12.50
        try:
            amount = Decimal(s)
        except InvalidOperation as exc:
            raise ValueError(f"Unparseable monetary value {value!r}") from exc
        if negative:
            amount = -amount
    else:
        raise ValueError(f"Expected a number or money string, got {type(value).__name__}")

    return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


_CURRENCY_ALIASES = {
    "$": "USD", "US$": "USD", "USD": "USD", "US DOLLAR": "USD", "US DOLLARS": "USD",
    "€": "EUR", "EUR": "EUR", "EURO": "EUR", "EUROS": "EUR",
    "£": "GBP", "GBP": "GBP", "POUND": "GBP", "POUNDS": "GBP", "POUND STERLING": "GBP",
}


def normalise_currency(value: Any) -> Any:
    """Map common symbols/names to ISO-4217. Unknown values pass through
    unchanged so the ``Literal`` check rejects them loudly."""
    if isinstance(value, str):
        return _CURRENCY_ALIASES.get(value.strip().upper(), value.strip().upper())
    return value


def _close(a: float, b: float, tol: float = MONEY_TOLERANCE) -> bool:
    # Small epsilon so 0.02 itself counts as "within tolerance" despite float noise.
    return abs(a - b) <= tol + 1e-9


# --------------------------------------------------------------------------- #
# Domain models
# --------------------------------------------------------------------------- #


class LineItem(BaseModel):
    """One billable row on the invoice."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: str = Field(min_length=1, max_length=300)
    quantity: int = Field(gt=0, description="Units billed; must be a positive integer")
    unit_price: float = Field(gt=0, description="Price per unit, 2dp")
    line_total: float = Field(ge=0, description="quantity * unit_price, 2dp")

    @field_validator("unit_price", "line_total", mode="before")
    @classmethod
    def _clean_money(cls, v: Any) -> float:
        return parse_money(v)

    @model_validator(mode="after")
    def _line_math(self) -> "LineItem":
        expected = round(self.quantity * self.unit_price, 2)
        if not _close(expected, self.line_total):
            raise ValueError(
                f"line_total {self.line_total:.2f} != quantity {self.quantity} x "
                f"unit_price {self.unit_price:.2f} = {expected:.2f} "
                f"(tolerance {MONEY_TOLERANCE})"
            )
        return self


class InvoiceExtraction(BaseModel):
    """The validated invoice record handed to downstream systems."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    invoice_number: str = Field(
        min_length=3,
        max_length=40,
        pattern=r"^[A-Z0-9][A-Z0-9\-/_.]*$",
        description="Upper-case invoice identifier, e.g. INV-2024-0917",
    )
    vendor_name: str = Field(min_length=2, max_length=200)
    invoice_date: date
    currency: Currency
    line_items: list[LineItem] = Field(min_length=1)
    subtotal: float = Field(ge=0)
    tax_amount: float = Field(ge=0)
    tax_rate_percent: Optional[float] = Field(
        default=None, ge=0, le=30, description="Stated tax/VAT rate, e.g. 8.25"
    )
    total_amount: float = Field(gt=0)

    # ---- field-level normalisation ---------------------------------------- #

    @field_validator("invoice_number", mode="before")
    @classmethod
    def _clean_invoice_number(cls, v: Any) -> Any:
        if isinstance(v, str):
            # Strip labels the LLM sometimes copies along: "Invoice No.: ", "#".
            v = re.sub(
                r"^(?i:invoice\s*(?:no\.?|number|#)?\s*[:#]|inv\.?\s*no\.?\s*[:#]?|#)\s*",
                "",
                v.strip(),
            )
            return re.sub(r"\s+", "", v).upper()
        return v

    @field_validator("invoice_date", mode="before")
    @classmethod
    def _clean_date(cls, v: Any) -> date:
        return parse_flexible_date(v)

    @field_validator("invoice_date", mode="after")
    @classmethod
    def _plausible_date(cls, v: date) -> date:
        if v.year < 2000:
            raise ValueError(f"invoice_date {v.isoformat()} is implausibly old (before 2000)")
        if v > date.today() + timedelta(days=365):
            raise ValueError(f"invoice_date {v.isoformat()} is more than a year in the future")
        return v

    @field_validator("currency", mode="before")
    @classmethod
    def _clean_currency(cls, v: Any) -> Any:
        return normalise_currency(v)

    @field_validator("subtotal", "tax_amount", "total_amount", mode="before")
    @classmethod
    def _clean_money(cls, v: Any) -> float:
        return parse_money(v)

    @field_validator("tax_rate_percent", mode="before")
    @classmethod
    def _clean_rate(cls, v: Any) -> Any:
        if isinstance(v, str):
            v = v.strip().rstrip("%").strip()
            return float(v) if v else None
        return v

    # ---- cross-field reconciliation --------------------------------------- #

    @model_validator(mode="after")
    def _reconcile(self) -> "InvoiceExtraction":
        problems: list[str] = []
        line_sum = round(sum(item.line_total for item in self.line_items), 2)

        if not _close(line_sum, self.subtotal):
            problems.append(
                f"sum(line_items.line_total) = {line_sum:.2f} but subtotal = {self.subtotal:.2f}"
            )
        if not _close(line_sum + self.tax_amount, self.total_amount):
            problems.append(
                f"sum(line_items) {line_sum:.2f} + tax_amount {self.tax_amount:.2f} = "
                f"{line_sum + self.tax_amount:.2f} but total_amount = {self.total_amount:.2f}"
            )
        if self.tax_rate_percent is not None:
            expected_tax = round(self.subtotal * self.tax_rate_percent / 100, 2)
            if not _close(expected_tax, self.tax_amount, TAX_RATE_TOLERANCE):
                problems.append(
                    f"tax_amount {self.tax_amount:.2f} does not match subtotal x "
                    f"{self.tax_rate_percent}% = {expected_tax:.2f}"
                )
        if problems:
            raise ValueError(
                "Reconciliation failed (tolerance "
                f"{MONEY_TOLERANCE}): " + "; ".join(problems)
            )
        return self

    # ---- helpers for the UI ---------------------------------------------- #

    def reconciliation(self) -> dict[str, Any]:
        line_sum = round(sum(i.line_total for i in self.line_items), 2)
        return {
            "line_items_sum": line_sum,
            "subtotal": self.subtotal,
            "tax_amount": self.tax_amount,
            "computed_total": round(line_sum + self.tax_amount, 2),
            "stated_total": self.total_amount,
            "delta": round(self.total_amount - (line_sum + self.tax_amount), 2),
            "balanced": _close(line_sum + self.tax_amount, self.total_amount),
        }


# --------------------------------------------------------------------------- #
# Pipeline result metadata
# --------------------------------------------------------------------------- #

ExecutionStatus = Literal[
    "SUCCESS",                  # valid on attempt 1
    "REPAIRED_VIA_REFLECTION",  # valid after >= 1 corrective re-prompt
    "REPAIRED_VIA_HEURISTIC",   # rescued by json_repair in Stage 3 (still fully validated)
    "DLQ_FAILED",               # irrecoverable; written to the dead-letter queue
]


class AttemptRecord(BaseModel):
    """One step in the audit trail shown in the UI."""

    attempt: int
    stage: Literal["STAGE_1_CONSTRAINED", "STAGE_2_REFLECTION", "STAGE_3_HEURISTIC"]
    prompt_dispatched: Optional[str] = None   # exact user prompt sent for this attempt
    prompt_chars: int = 0
    raw_output: Optional[str] = None
    validation_errors: list[dict[str, Any]] = Field(default_factory=list)
    fault_injected: Optional[str] = None
    passed: bool = False
    duration_ms: int = 0


class ExtractionResult(BaseModel):
    """Contract returned by ``extract_with_retry``.

    ``validated_data`` is either a fully valid ``InvoiceExtraction`` or ``None``.
    It is never a half-filled object.
    """

    validated_data: Optional[InvoiceExtraction] = None
    attempts_used: int = 0
    error_log: list[str] = Field(default_factory=list)
    execution_status: ExecutionStatus
    attempts: list[AttemptRecord] = Field(default_factory=list)
    dlq_path: Optional[str] = None
    duration_ms: int = 0
