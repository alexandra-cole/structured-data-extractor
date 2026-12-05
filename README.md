# Structured Data Extractor: Resilient Invoice Extraction with Pydantic v2

A fault-tolerant pipeline that turns **messy invoices (scanned-style PDFs, noisy HTML, raw text)** into
**strictly validated Pydantic v2 records**. An LLM does the semantic extraction under token-level
constrained decoding. Every output then has to pass a deterministic validation gate before it can reach a
downstream system. Failures self-heal through a **reflection loop**, then a **`json_repair` heuristic**, and
anything still broken goes to a **dead-letter queue (DLQ)** for human review. Nothing crashes, and no
half-empty record is ever released.

**Domain:** Commercial invoices · **Validation strategy:** Pydantic v2 + OpenAI Structured Outputs + reflection self-correction

---

## 1. System architecture & data flow

```mermaid
flowchart TD
    A[📄 Document ingestion<br/>PDF · HTML · text] --> B[Text extraction & cleanup<br/>pypdf · BeautifulSoup · whitespace normalisation]
    B --> C[Stage 1: constrained LLM decoding<br/>OpenAI Structured Outputs, strict JSON schema]
    C --> D{Pydantic v2 validation gate<br/>field validators + model_validator reconciliation}
    D -- pass --> E[✅ ExtractionResult<br/>SUCCESS / REPAIRED_VIA_REFLECTION]
    E --> F[Streamlit UI · downstream ERP / SQL]
    D -- fail --> G{Reflection enabled and<br/>attempts &lt; max_retries?}
    G -- yes --> H[Stage 2: reflection prompt<br/>exact error diff + relevant snippet<br/>exponential backoff]
    H --> C
    G -- no --> I[Stage 3: json_repair heuristic]
    I --> J{Re-validate with the same strict schema}
    J -- pass --> K[🩹 REPAIRED_VIA_HEURISTIC]
    J -- fail --> L[🪦 Dead-letter queue<br/>dlq/dead_letter_queue.jsonl<br/>DLQ_FAILED · validated_data = None]
```

```
structured-data-extractor/
├── pyproject.toml          # uv-managed project (Python 3.11+)
├── .env.example            # OPENAI_API_KEY, model, tuning knobs
├── Dockerfile · docker-compose.yml
├── README.md
├── ai_prompt_log.md        # AI generation prompt + audit of the AI's output
├── samples/
│   ├── invoice_golden.pdf  # clean "golden" invoice
│   ├── invoice_messy.pdf   # ordinal dates, $1,249.50, multi-line address, distractor amounts
│   ├── vendor_contract.html# EU formatting (€ 1.249,50), scripts/cookie banner noise, hidden text
│   └── corrupted_scan.txt  # unrecoverable OCR garbage (DLQ path)
├── scripts/make_samples.py # regenerates the sample PDFs
├── src/
│   ├── schemas.py          # Pydantic v2 data contract + deterministic pre-parsers
│   ├── extractor.py        # ingestion, OpenAI constrained decoding, 3-stage engine
│   ├── fallback.py         # error diffs, reflection prompt, json_repair, DLQ
│   └── app.py              # Streamlit UI
├── tests/
│   ├── test_extraction.py  # golden doc, constraints, reconciliation, parsers, ingestion
│   └── test_fallbacks.py   # reflection healing, token-bloat guard, heuristic repair, DLQ
└── dlq/                    # dead-letter queue output (git-ignored)
```

## 2. Installation & setup (uv, Python 3.11+)

```bash
# 1. Install uv (https://docs.astral.sh/uv/)
curl -LsSf https://astral.sh/uv/install.sh | sh        # macOS / Linux
# powershell -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows

# 2. Get the code and dependencies
git clone https://github.com/<your-username>/structured-data-extractor.git
cd structured-data-extractor
uv python pin 3.11
uv sync                      # creates .venv and installs runtime + dev deps

# 3. Configure secrets
cp .env.example .env         # then put your OPENAI_API_KEY in .env
```

The project was scaffolded with:
`uv init structured-data-extractor && uv add pydantic openai pypdf beautifulsoup4 python-dotenv streamlit json-repair && uv add --dev pytest reportlab`

> `instructor` is intentionally **not** used. Its built-in retry loop would hide the reflection
> step that this project needs to show and audit. Constrained decoding comes straight from OpenAI
> Structured Outputs (`response_format={"type": "json_schema", "strict": true}`), with an automatic
> fallback to JSON mode for models that lack schema support.

## 3. Schema specification (data contract)

**`LineItem`** (`extra="forbid"`)

| Field | Type | Rules |
|---|---|---|
| `description` | `str` | 1–300 chars, whitespace stripped |
| `quantity` | `int` | `> 0` |
| `unit_price` | `float` | `> 0`; money pre-parser (`"$249.90"` → `249.9`) |
| `line_total` | `float` | `≥ 0`; money pre-parser |
| *model validator* | | `quantity × unit_price == line_total` (±0.02) |

**`InvoiceExtraction`** (`extra="forbid"`, so hallucinated keys such as `discount` are rejected)

| Field | Type | Rules |
|---|---|---|
| `invoice_number` | `str` | regex `^[A-Z0-9][A-Z0-9\-/_.]*$`, 3–40 chars; labels such as "Invoice No.:" stripped, upper-cased |
| `vendor_name` | `str` | 2–200 chars |
| `invoice_date` | `date` | custom pre-parser (`"12th of Oct, 2024"` → `2024-10-12`); impossible dates rejected; year ≥ 2000 and ≤ 1 year in the future |
| `currency` | `Literal["USD","EUR","GBP"]` | `$ € £`, `US$`, `Euro` normalised; anything else rejected |
| `line_items` | `list[LineItem]` | at least 1 |
| `subtotal`, `tax_amount` | `float` | `≥ 0`; money pre-parser handles `1,249.50`, `1.249,50`, `(12.00)` |
| `tax_rate_percent` | `float \| None` | 0–30; `"8.25%"` accepted |
| `total_amount` | `float` | `> 0` |
| *model validator* | | Σ line_total == subtotal; Σ line_total + tax == total; subtotal × rate ≈ tax (all with explicit tolerances, never float `==`) |

**`ExtractionResult`**: `validated_data: InvoiceExtraction | None`, `attempts_used: int`, `error_log: list[str]`,
`execution_status: Literal["SUCCESS","REPAIRED_VIA_REFLECTION","REPAIRED_VIA_HEURISTIC","DLQ_FAILED"]`, plus a per-attempt
audit trail (`attempts`: stage, exact prompt dispatched, raw output, field-level errors, timings) and `dlq_path`.

> `REPAIRED_VIA_HEURISTIC` extends the three statuses in the brief. Without it, a Stage-3 rescue would have
> to be mislabelled as reflection or as a failure.

**Retry semantics:** `max_retries` is the total LLM-call budget. `max_retries=3` means 1 constrained attempt plus up to
2 reflection retries, with exponential backoff and full jitter between them. Stage 3 makes no extra LLM call.

## 4. Execution commands

```bash
uv run streamlit run src/app.py            # web UI → http://localhost:8501
uv run pytest -v                           # full QA suite (offline; LLM is mocked)
uv run python scripts/make_samples.py      # regenerate sample PDFs

docker compose up --build                  # containerised demo → http://localhost:8501
```

### Using the UI
1. Pick a sample (or upload a PDF/HTML file, or paste text) and press **Run extraction**.
2. **Reflection loop** toggle: off means a failure goes straight to Stage 3 / DLQ.
3. **Fault injection** (demo): corrupts the model's *first* response (impossible date, inflated total, or bad
   currency) so you can watch Pydantic catch the error and the reflection loop heal it. The injected fault is labelled in the audit log.
4. **💥 Simulate Edge Case Failure**: forces an irrecoverable payload on every attempt, which ends in a DLQ record. Needs no API key.

### Deployment
* **Streamlit Community Cloud:** main file `src/app.py`; put `OPENAI_API_KEY` in *App settings → Secrets*.
  Streamlit exposes root-level secrets as environment variables, which the app reads.
* **Docker:** `.env` is passed at runtime with `env_file` and is never baked into the image. The DLQ is volume-mounted to `./dlq`.

## 5. AI audit log summary

The baseline engine was generated with an AI coding assistant from the prompt in
[`ai_prompt_log.md`](ai_prompt_log.md), then audited against the four anti-patterns in the brief. Key corrections:

| # | Anti-pattern found in the AI draft | Fix | Guarded by |
|---|---|---|---|
| 1 | Pydantic v1/v2 collision: `@validator`, `.dict()`, `class Config` | v2 `@field_validator` / `@model_validator`, `model_dump()`, `ConfigDict` | whole suite (v2-only) |
| 2 | Context stuffing: full document re-sent on every retry | `relevant_context()` sends only the lines related to the failing fields, capped at 2,500 chars | `test_reflection_prompt_does_not_resend_whole_document` |
| 3 | Fallback swallowed errors and returned `model_construct()` objects full of `None` | Stage 3 re-validates strictly; failure means `validated_data=None` plus a DLQ record | `test_irrecoverable_payload_routes_to_dlq_without_crashing` |
| 4 | Date fragility: `"12th of Oct, 2024"` crashed | Deterministic `parse_flexible_date` in a `mode="before"` validator | `test_flexible_date_parser` |
| 5 | Float equality in reconciliation (`==`) | Explicit ±0.02 tolerance, half-up rounding through `Decimal` | `test_within_tolerance_is_accepted` |
| 6 | Unbounded `while True` retry, no backoff, LLM exceptions crashed the worker | Bounded attempt budget, jittered backoff, exceptions logged then routed to the DLQ | `test_llm_exceptions_are_contained_and_dlq_recorded` |

Full prompt, baseline excerpts and before/after diffs are in [`ai_prompt_log.md`](ai_prompt_log.md).
