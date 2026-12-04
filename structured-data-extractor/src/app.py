"""
app.py: Streamlit UI for the SchemaExtractor pipeline.

    uv run streamlit run src/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run src/app.py` only puts src/ on the path
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.extractor import (  # noqa: E402
    FAULTS,
    FaultInjectingClient,
    OpenAIStructuredClient,
    SchemaExtractor,
    load_document,
)
from src.fallback import DeadLetterQueue, errors_as_text  # noqa: E402
from src.schemas import ExtractionResult  # noqa: E402

load_dotenv(ROOT / ".env")
SAMPLES = ROOT / "samples"
DLQ = DeadLetterQueue(ROOT / os.getenv("DLQ_PATH", "dlq/dead_letter_queue.jsonl"))

st.set_page_config(page_title="SchemaExtractor", page_icon="🧾", layout="wide")

STATUS_STYLE = {
    "SUCCESS": ("✅", "#15803d", "Valid on first attempt"),
    "REPAIRED_VIA_REFLECTION": ("🔁", "#1d4ed8", "Self-healed by the reflection loop"),
    "REPAIRED_VIA_HEURISTIC": ("🩹", "#a16207", "Rescued by json_repair, then fully re-validated"),
    "DLQ_FAILED": ("🪦", "#b91c1c", "Irrecoverable: routed to the dead-letter queue"),
}


def badge(text: str, color: str) -> str:
    return (
        f"<span style='background:{color};color:white;padding:6px 14px;border-radius:999px;"
        f"font-weight:600;font-size:0.95rem'>{text}</span>"
    )


# --------------------------------------------------------------------------- #
# Sidebar: pipeline controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Pipeline controls")
    env_key = os.getenv("OPENAI_API_KEY", "")
    typed_key = st.text_input(
        "OpenAI API key",
        type="password",
        placeholder="loaded from .env" if env_key else "sk-...",
        help="Read from .env / the host's secret manager. Typing one here overrides it for this session only.",
    )
    api_key = typed_key or env_key
    st.caption("🔑 API key: " + ("configured" if api_key else "**missing**"))
    model = st.text_input("Model", value=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    st.divider()
    enable_reflection = st.toggle("Reflection self-correction loop", value=True)
    max_retries = st.slider("max_retries (total LLM-call budget)", 1, 5, 3, disabled=not enable_reflection)
    fault = st.selectbox(
        "Fault injection (demo)",
        options=[k for k in FAULTS if k != "irrecoverable"],
        format_func=lambda k: FAULTS[k],
        help="Deliberately corrupts the model's FIRST response before validation, so you can watch "
        "Pydantic catch it and the reflection loop heal it.",
    )
    st.divider()
    dlq_rows = DLQ.read_all()
    st.metric("Dead-letter queue entries", len(dlq_rows))
    st.caption(f"`{DLQ.path.relative_to(ROOT) if DLQ.path.is_relative_to(ROOT) else DLQ.path}`")


# --------------------------------------------------------------------------- #
# Header and document input
# --------------------------------------------------------------------------- #
st.title("🧾 SchemaExtractor")
st.caption(
    "Messy PDF / HTML ➜ constrained LLM decoding ➜ Pydantic v2 validation gate ➜ "
    "reflection loop ➜ json_repair ➜ dead-letter queue"
)

source = st.radio("Document source", ["Sample file", "Upload", "Paste text / HTML"], horizontal=True)
doc_name, doc_bytes = None, None
if source == "Sample file":
    samples = sorted(p.name for p in SAMPLES.iterdir() if p.suffix in {".pdf", ".html", ".txt"})
    default = samples.index("invoice_messy.pdf") if "invoice_messy.pdf" in samples else 0
    doc_name = st.selectbox("Sample", samples, index=default)
    doc_bytes = (SAMPLES / doc_name).read_bytes()
elif source == "Upload":
    up = st.file_uploader("Upload a messy invoice", type=["pdf", "html", "htm", "txt"])
    if up is not None:
        doc_name, doc_bytes = up.name, up.getvalue()
else:
    pasted = st.text_area("Paste raw text or HTML", height=180)
    if pasted.strip():
        doc_name, doc_bytes = "pasted.txt", pasted.encode("utf-8")

c1, c2, _ = st.columns([1.2, 1.6, 3])
run_clicked = c1.button("▶️ Run extraction", type="primary", disabled=doc_bytes is None)
sim_clicked = c2.button("💥 Simulate Edge Case Failure", help="Forces an irrecoverable payload on every attempt → DLQ")


def run_pipeline(fault_mode: str) -> None:
    if doc_bytes is None:
        name, data = "corrupted_scan.txt", (SAMPLES / "corrupted_scan.txt").read_bytes()
    else:
        name, data = doc_name, doc_bytes
    try:
        text = load_document(name, data)
    except Exception as exc:  # unreadable upload should never crash the app
        st.error(f"Could not read {name}: {exc}")
        return

    inner = None
    if fault_mode != "irrecoverable":
        if not api_key:
            st.error("Add your OpenAI API key in the sidebar or .env to run a live extraction.")
            return
        inner = OpenAIStructuredClient(model=model, api_key=api_key)
    llm = FaultInjectingClient(inner, fault_mode)
    extractor = SchemaExtractor(llm, dlq=DLQ)

    with st.status(f"Extracting **{name}**…", expanded=True) as status:
        result = extractor.extract_with_retry(
            text,
            max_retries=max_retries if enable_reflection else 1,
            enable_reflection=enable_reflection,
            on_event=status.write,
        )
        icon, _, label = STATUS_STYLE[result.execution_status]
        status.update(
            label=f"{icon} {result.execution_status} · {label}",
            state="error" if result.execution_status == "DLQ_FAILED" else "complete",
            expanded=False,
        )
    st.session_state.update(result=result.model_dump(mode="json"), document=text, doc_name=name)


if run_clicked:
    run_pipeline(fault)
if sim_clicked:
    run_pipeline("irrecoverable")

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
if "result" not in st.session_state:
    st.info("Pick a document and press **Run extraction**.")
    st.stop()

result = ExtractionResult.model_validate(st.session_state["result"])
document: str = st.session_state["document"]
icon, color, label = STATUS_STYLE[result.execution_status]

st.divider()
st.markdown(badge(f"{icon} {result.execution_status}", color) + f"&nbsp;&nbsp;{label}", unsafe_allow_html=True)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Document", st.session_state["doc_name"])
m2.metric("LLM attempts used", result.attempts_used)
m3.metric("Validation errors captured", len(result.error_log))
m4.metric("Wall time", f"{result.duration_ms / 1000:.2f}s")

# Reconciliation badge
st.subheader("Reconciliation")
if result.validated_data is not None:
    rec = result.validated_data.reconciliation()
    ok = rec["balanced"]
    st.markdown(
        badge("✔ BALANCED" if ok else "✘ MISMATCH", "#15803d" if ok else "#b91c1c")
        + f"&nbsp;&nbsp; Σ line items **{rec['line_items_sum']:,.2f}** + tax **{rec['tax_amount']:,.2f}**"
        f" = **{rec['computed_total']:,.2f}** vs stated total **{rec['stated_total']:,.2f}**"
        f" (Δ {rec['delta']:+.2f}, tolerance ±0.02)",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        badge("⛔ NOT RECONCILED", "#6b7280")
        + "&nbsp;&nbsp;No record passed validation, so nothing was released downstream.",
        unsafe_allow_html=True,
    )

# Side-by-side view
left, right = st.columns(2)
with left:
    st.subheader("📄 Raw document (pre-processed text)")
    st.text_area("raw", document, height=460, disabled=True, label_visibility="collapsed")
with right:
    st.subheader("🧱 Validated Pydantic payload")
    if result.validated_data is not None:
        st.json(result.validated_data.model_dump(mode="json"))
    else:
        st.error("validated_data = None (no half-empty objects are ever returned)")
        if result.dlq_path:
            st.caption(f"Payload recorded for human review in `{result.dlq_path}`")

if result.validated_data is not None:
    st.subheader("Line items")
    st.dataframe([li.model_dump() for li in result.validated_data.line_items])

# Audit log
st.subheader("🔍 Step-by-step audit log")
first_prompt = result.attempts[0].prompt_chars if result.attempts else 0
for a in result.attempts:
    mark = "✅ passed" if a.passed else "❌ failed"
    with st.expander(
        f"Attempt {a.attempt} · {a.stage} · {mark} · {a.duration_ms} ms"
        + (f" · prompt {a.prompt_chars:,} chars" if a.prompt_chars else ""),
        expanded=(a.stage != "STAGE_1_CONSTRAINED") or not a.passed,
    ):
        if a.fault_injected:
            st.warning(f"Fault injected into this response for the demo: **{FAULTS[a.fault_injected]}**")
        if a.validation_errors:
            st.markdown("**Pydantic ValidationError (field-level diff)**")
            st.dataframe(a.validation_errors)
            st.code(errors_as_text(a.validation_errors), language="text")
        if a.prompt_dispatched and a.stage == "STAGE_2_REFLECTION":
            st.markdown(
                f"**Corrective prompt dispatched** ({a.prompt_chars:,} chars vs {first_prompt:,} for attempt 1; "
                "carries only the error diff and relevant lines, not the full document)"
            )
            st.code(a.prompt_dispatched, language="markdown")
        elif a.prompt_dispatched:
            st.markdown(f"**Prompt dispatched** (first 600 of {a.prompt_chars:,} chars; full document)")
            st.code(a.prompt_dispatched[:600] + ("\n[...]" if a.prompt_chars > 600 else ""), language="text")
        st.markdown("**Raw model output**" if a.stage != "STAGE_3_HEURISTIC" else "**json_repair output**")
        if a.raw_output:
            try:
                st.code(json.dumps(json.loads(a.raw_output), indent=2), language="json")
            except (json.JSONDecodeError, TypeError):
                st.code(a.raw_output, language="text")
        else:
            st.caption("(no output)")

if result.error_log:
    with st.expander("Error log (ExtractionResult.error_log)"):
        st.code("\n".join(result.error_log), language="text")

# DLQ viewer
st.subheader("🪦 Dead-letter queue")
rows = DLQ.read_all()
if rows:
    st.caption(f"{len(rows)} record(s) awaiting human review in `{DLQ.path.name}`. Latest:")
    st.json(rows[-1], expanded=False)
    st.download_button(
        "Download DLQ (.jsonl)",
        DLQ.path.read_bytes(),
        file_name=DLQ.path.name,
        mime="application/jsonl",
    )
else:
    st.caption("Empty: nothing has failed irrecoverably yet.")
