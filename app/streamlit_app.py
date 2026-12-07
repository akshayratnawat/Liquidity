# =============================================================================
# streamlit_app.py  --  Simple, transparent demo UI for the credit agent
# =============================================================================
# A deliberately minimal Streamlit app for demo purposes. The user picks one of
# three companies, triggers the FINAL LangGraph v2 agent, and watches - live -
# every backend step (each tool call, each tool result, the hard-guardrail check)
# before seeing the recommendation, confidence, rationale, and key signals.
#
# All agent logic lives in credit_agent.py; this file is presentation only.
# =============================================================================
import json
import time

import streamlit as st

import credit_agent as ca

# -----------------------------------------------------------------------------
# Rate limiting: prevent excessive API calls per session.
# Allows MAX_CALLS_PER_WINDOW assessments within WINDOW_SECONDS. Resets after
# the window expires. Protects against runaway costs during demos/development.
# -----------------------------------------------------------------------------
MAX_CALLS_PER_WINDOW = 10
WINDOW_SECONDS = 60

def _rate_limit_ok() -> bool:
    """Return True if the caller is within the allowed call budget, else False."""
    now = time.time()
    if "rate_window_start" not in st.session_state:
        st.session_state.rate_window_start = now
        st.session_state.rate_call_count = 0

    # Reset the window if it has expired.
    if now - st.session_state.rate_window_start > WINDOW_SECONDS:
        st.session_state.rate_window_start = now
        st.session_state.rate_call_count = 0

    if st.session_state.rate_call_count >= MAX_CALLS_PER_WINDOW:
        return False

    st.session_state.rate_call_count += 1
    return True

# -----------------------------------------------------------------------------
# Page setup
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Credit Assessment Agent", page_icon=None, layout="centered")

# Small palette so the recommendation reads at a glance (green/amber/red).
_REC_STYLE = {
    "Continue": ("#e7f7ed", "#1a7f37", "Continue"),
    "Review": ("#fff6e5", "#b25e00", "Review"),
    "No-Go": ("#fdecec", "#b3261e", "No-Go"),
}
_CONF_STYLE = {"low": "#b3261e", "medium": "#b25e00", "high": "#1a7f37"}

# Friendly labels for each tool, so the live trace is readable by a non-engineer.
_TOOL_LABELS = {
    "profile_tool": "Company profile",
    "commercial_traction_tool": "Commercial traction",
    "customer_momentum_tool": "Customer momentum",
    "business_health_tool": "Business health",
    "peer_benchmark_tool": "Peer benchmark",
    "guardrail_check_tool": "Hard-guardrail check",
}

st.title("Credit Assessment Agent")
st.caption(
    f"First-pass triage - LangGraph v2 agent on Google {ca.GEMINI_MODEL}. "
    "The panel below shows exactly what the agent does behind the scenes."
)

# -----------------------------------------------------------------------------
# Preflight: is the API key configured?
# -----------------------------------------------------------------------------
if not ca.api_key_present():
    st.error(
        "No Gemini API key found. Add `GEMINI_API_KEY` to "
        "the `.env` file at the repo root and restart the app."
    )
    st.stop()

# -----------------------------------------------------------------------------
# Company picker (three curated real companies) + profile preview
# -----------------------------------------------------------------------------
company_id = st.selectbox(
    "Select a company to assess",
    options=list(ca.DEMO_COMPANIES.keys()),
    format_func=lambda cid: f"{cid}  -  {ca.DEMO_COMPANIES[cid]}",
)

with st.expander("Company profile the agent will see (raw source fields)", expanded=False):
    # Show only the auditable source fields the agent is allowed to reason over.
    st.json(ca.get_profile(company_id))

run = st.button("Run assessment", type="primary")


# -----------------------------------------------------------------------------
# Rendering helpers
# -----------------------------------------------------------------------------
def _render_recommendation(rec: str, confidence: str, rationale: str) -> None:
    """Draw the headline decision: a coloured recommendation pill + confidence."""
    bg, fg, label = _REC_STYLE.get(rec, ("#eee", "#333", rec))
    conf_color = _CONF_STYLE.get(confidence, "#333")
    st.markdown(
        f"""
        <div style="display:flex; gap:12px; align-items:center; margin:8px 0 4px 0;">
          <div style="background:{bg}; color:{fg}; font-weight:700; font-size:1.15rem;
                      padding:10px 18px; border-radius:10px;">{label}</div>
          <div style="color:#555;">Confidence:
            <span style="color:{conf_color}; font-weight:700;">{confidence}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(rationale)


# -----------------------------------------------------------------------------
# Run the agent and stream its reasoning live
# -----------------------------------------------------------------------------
if run:
    # Enforce per-session rate limit to prevent runaway API costs.
    if not _rate_limit_ok():
        st.error(
            f"Rate limit reached ({MAX_CALLS_PER_WINDOW} assessments per "
            f"{WINDOW_SECONDS}s). Please wait before running another assessment."
        )
        st.stop()

    signals: dict = {}     # tool name -> parsed result (for the "key signals" section)
    final: dict | None = None
    guardrail_event: dict | None = None
    step = 0

    # The live backend trace sits inside a status container so it reads as a log.
    with st.status("Agent is gathering evidence...", expanded=True) as status:
        try:
            for event in ca.assess_stream(company_id):
                kind = event["kind"]

                if kind == "tool_calls":
                    # The model decided to call one or more tools this turn.
                    for call in event["calls"]:
                        step += 1
                        label = _TOOL_LABELS.get(call["name"], call["name"])
                        st.markdown(f"**Step {step} - calling `{call['name']}`** ({label})")

                elif kind == "tool_result":
                    # The tool returned its slice of evidence; show it inline.
                    label = _TOOL_LABELS.get(event["name"], event["name"])
                    signals[event["name"]] = event["content"]
                    with st.expander(f"↳ {label} returned", expanded=False):
                        st.json(event["content"])

                elif kind == "thought" and event["content"]:
                    # Any interim natural-language reasoning from the model.
                    st.caption(event["content"])

                elif kind == "guardrail":
                    guardrail_event = event
                    if event["triggered"]:
                        note = f"Hard guardrail fired: `{event['reason']}`."
                        if event["overrode"]:
                            note += f" Overrode the model's proposed **{event['proposed']}** to **No-Go**."
                        st.warning(note)
                    else:
                        st.success("Hard-guardrail check passed - no forced override.")

                elif kind == "final":
                    final = event

            status.update(label="Assessment complete", state="complete", expanded=False)
        except Exception as error:  # surface any provider/data error cleanly
            status.update(label="Assessment failed", state="error")
            st.exception(error)
            st.stop()

    # -------------------------------------------------------------------------
    # Final decision
    # -------------------------------------------------------------------------
    if final:
        st.subheader("Recommendation")
        _render_recommendation(final["recommendation"], final["confidence"], final["rationale"])

        # Key signals the agent considered (the tool observations), for transparency.
        st.subheader("Key signals considered")
        # Present the six tools in a stable, readable order.
        order = ["profile_tool", "commercial_traction_tool", "customer_momentum_tool",
                 "business_health_tool", "peer_benchmark_tool", "guardrail_check_tool"]
        for name in order:
            if name in signals:
                with st.expander(_TOOL_LABELS.get(name, name), expanded=False):
                    st.json(signals[name])

        # A compact machine-readable copy of the decision for auditing / export.
        with st.expander("Raw decision (JSON)", expanded=False):
            st.code(json.dumps({
                "company_id": company_id,
                "recommendation": final["recommendation"],
                "confidence": final["confidence"],
                "rationale": final["rationale"],
                "guardrail_triggered": bool(guardrail_event and guardrail_event["triggered"]),
                "guardrail_reason": guardrail_event["reason"] if guardrail_event else None,
            }, indent=2), language="json")

st.divider()
st.caption(
    "Data limitation: the company table holds business-health and engagement signals only "
    "(no revenue, cash-flow, or payment history). The agent proxies credit signals from "
    "product-sales counts and customer engagement and never claims financial evidence the "
    "data does not contain."
)
