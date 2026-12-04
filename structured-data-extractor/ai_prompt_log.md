# AI Prompt Log & Technical Audit

| | |
|---|---|
| **Assistant used** | Claude (Anthropic) |
| **Goal** | Generate the baseline extraction engine, reflection repair loop and parsing logic |
| **What I kept** | Overall 3-stage structure, OpenAI client wiring, Streamlit layout |
| **What I rewrote** | Validators (v1 → v2), retry prompt construction, Stage-3 fallback, date and money parsing, reconciliation math, retry bounds |

---

## 1. Generation prompt (adapted from the course template)

```text
You are a Staff AI Systems Engineer specializing in reliable programmatic LLM integration.
I need an automated, fault-tolerant unstructured data extractor in Python 3.11+ that parses raw
PDF text or HTML documents into strictly validated Pydantic v2 models.

Core Requirements:
1. Data Model (src/schemas.py):
   - Define a `LineItem` model: description (str), quantity (int > 0), unit_price (float > 0), line_total (float).
   - Define an `InvoiceExtraction` model: invoice_number (str), vendor_name (str), invoice_date (date),
     line_items (List[LineItem]), subtotal (float), tax_amount (float), total_amount (float),
     currency (Literal["USD", "EUR", "GBP"]).
   - Include a @model_validator(mode="after") verifying that
     sum(item.line_total for item in line_items) + tax_amount == total_amount (within 0.02 tolerance).
2. Extraction Engine (src/extractor.py):
   - Ingest raw text extracted via `pypdf` or `beautifulsoup4`.
   - Use `instructor` or native OpenAI client with `response_format={"type": "json_object"}` or structured output schemas.
   - Implement `extract_with_retry(raw_text: str, max_retries: int = 3) -> ExtractionResult`:
     1. Attempt Stage 1: Native constrained structured decoding.
     2. If Pydantic ValidationError is raised, intercept the error trace.
     3. Attempt Stage 2 (Reflection Repair): Construct a corrective re-prompt feeding the model:
        - The original context snippet.
        - The previously generated malformed JSON.
        - The exact Pydantic ValidationError message and field locations (err['loc'], err['msg']).
     4. Attempt Stage 3 (Heuristic Fallback): If max retries are exceeded, pass the payload through
        `json_repair`, attempt partial extraction, or dump to a Dead-Letter Queue (DLQ) file with a failure flag.
3. Result Metadata:
   - Return an `ExtractionResult` containing: validated_data (Optional[InvoiceExtraction]), attempts_used (int),
     error_log (List[str]), and execution_status (Literal["SUCCESS", "REPAIRED_VIA_REFLECTION", "DLQ_FAILED"]).

Provide production-grade, well-commented code split into `schemas.py`, `extractor.py`, and `fallback.py`.
Also build a Streamlit UI with a side-by-side raw vs. validated view, a reconciliation badge,
a step-by-step retry/audit log and a "Simulate Edge Case Failure" button.
```

### Prompt revisions

| Rev | Change | Why |
|---|---|---|
| 2 | Added: *"Use OpenAI Structured Outputs with `strict: true`, not instructor."* | instructor's internal `max_retries` hid the reflection step, so failed attempts never surfaced in the audit log. |
| 3 | Added: *"Retries must send only the failing fields and the relevant document lines, never the full document."* | The first draft re-sent the whole document on every retry (finding #2). |
| 4 | Added: *"Stage 3 must re-validate with the same strict schema; never return partially-filled objects."* | The first draft returned `model_construct()` objects (finding #3). |

---

## 2. Audit of the AI-generated baseline

### Finding #1: Pydantic v1 / v2 syntax collision ❌ → ✅
The baseline mixed v1 decorators and methods into a project pinned to Pydantic 2.x. That raises deprecation
warnings today, and `@validator` with `values` silently changed semantics in v2.

```python
# BEFORE (AI baseline): v1 idioms
from pydantic import BaseModel, validator

class InvoiceExtraction(BaseModel):
    ...
    class Config:
        extra = "forbid"

    @validator("total_amount")
    def check_total(cls, v, values):
        items = values.get("line_items", [])
        ...
payload = result.dict()
```

```python
# AFTER (src/schemas.py): v2 only
model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

@field_validator("subtotal", "tax_amount", "total_amount", mode="before")
@classmethod
def _clean_money(cls, v: Any) -> float:
    return parse_money(v)

@model_validator(mode="after")
def _reconcile(self) -> "InvoiceExtraction":
    ...
payload = record.model_dump(mode="json")
```
Cross-field checks moved from a field validator that read `values` (field-order dependent) into
`@model_validator(mode="after")`, which only runs once every field is already valid.

### Finding #2: Context stuffing & token bloat in the retry loop ❌ → ✅
The baseline appended to one growing `messages` list, so every retry re-sent the whole document, plus all earlier outputs,
plus all earlier errors. On a 20-page document a 3-attempt run cost roughly 3× the tokens of the useful work.

```python
# BEFORE (AI baseline)
messages.append({"role": "assistant", "content": raw})
messages.append({"role": "user", "content": f"Fix these errors: {e}\n\nDocument:\n{raw_text}"})
```

```python
# AFTER (src/fallback.py): fresh, compact prompt each retry
snippet = relevant_context(document, error_rows)     # only lines related to failing fields, ≤ 2,500 chars
prompt  = build_reflection_prompt(document, last_raw, last_errors, attempt)
```
`relevant_context()` maps each failing field (`invoice_date`, `currency`, `line_items.*`, root reconciliation)
to a regex for the lines that matter, keeps a few header lines as anchors, and hard-caps the snippet.
**Test:** `test_reflection_prompt_does_not_resend_whole_document`. The retry prompt is < 6,000 chars against a
> 15,000-char first prompt. The UI shows both prompt sizes side by side.

### Finding #3: Loss of deterministic schema enforcement ❌ → ✅
When retries ran out, the baseline "recovered" by building an unvalidated object, so a record with
`None` dates and totals would have flowed into accounting marked as a success.

```python
# BEFORE (AI baseline)
except ValidationError:
    data = json_repair.loads(raw)
    return ExtractionResult(
        validated_data=InvoiceExtraction.model_construct(**data),   # bypasses ALL validation
        execution_status="SUCCESS", ...)
```

```python
# AFTER (src/extractor.py, Stage 3)
repaired = heuristic_repair(last_raw)                 # syntax-only repair, invents no values
model = InvoiceExtraction.model_validate(repaired)    # same strict gate as Stage 1
# on failure → validated_data=None, execution_status="DLQ_FAILED", JSONL record written
```
The DLQ record keeps `best_effort_payload` **for a human reviewer only**. It is never returned as data.
**Tests:** `test_irrecoverable_payload_routes_to_dlq_without_crashing`, `test_heuristic_repair_rescues_truncated_json`.

### Finding #4: Date & type coercion fragility ❌ → ✅
The baseline relied on Pydantic's built-in `date` parsing. `"12th of Oct, 2024"` (straight from the messy
sample) and `"$1,249.50"` both raised errors that had nothing to do with the model's understanding, so retries were wasted.

```python
# AFTER (src/schemas.py): deterministic pre-parsers in mode="before" validators
parse_flexible_date("12th of Oct, 2024")  # → date(2024, 10, 12)
parse_money("€ 1.249,50")                 # → 1249.5
parse_money("$1,249.50")                  # → 1249.5
```
Impossible dates (`"31st of Feb, 2024"`) are still rejected with an actionable message, which feeds the reflection prompt.
**Tests:** `test_flexible_date_parser`, `test_money_parser`, `test_messy_strings_coerced_into_clean_record`.

### Finding #5 (extra): float equality in reconciliation ❌ → ✅
```python
# BEFORE
if sum(i.line_total for i in self.line_items) + self.tax_amount != self.total_amount: raise ...
```
Exact float comparison breaks on ordinary invoice math: in Python, `3 * 1.01 == 3.03` is `False`
(`3.0300000000000002`), and documents round tax to the cent anyway. The fix uses an explicit `MONEY_TOLERANCE = 0.02`
and `Decimal` half-up rounding. **Test:** `test_within_tolerance_is_accepted`.

### Finding #6 (extra): unbounded retries & crash on provider errors ❌ → ✅
The baseline used `while True` with a counter that only increased on `ValidationError`. An `openai.APITimeoutError`
skipped the increment and crashed the worker. Fixed with a bounded `for attempt in range(...)` loop, exponential backoff
with full jitter, and every exception captured into `error_log`, so the run always ends in a result or a DLQ record.
**Test:** `test_llm_exceptions_are_contained_and_dlq_recorded`.

---

## 3. Human verification

* `uv run pytest -v`: **29 tests pass** (golden extraction, constraint rejection, reconciliation, parsers,
  HTML ingestion, reflection healing, token-bloat guard, heuristic repair, DLQ routing, provider-error containment).
* Manual UI checks with the live model: golden PDF → `SUCCESS`; messy PDF and EU-formatted HTML → `SUCCESS`; fault injection
  (malformed date / inflated total / bad currency) → `REPAIRED_VIA_REFLECTION` on attempt 2; reflection off with a fault → `DLQ_FAILED`;
  "Simulate Edge Case Failure" → `DLQ_FAILED` with a JSONL record.
