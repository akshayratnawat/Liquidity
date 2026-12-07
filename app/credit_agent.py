# =============================================================================
# credit_agent.py  --  Reusable, Streamlit-free credit-assessment agent
# =============================================================================
# This module packages the final LangGraph v2 agent so a UI (streamlit_app.py)
# can import and run it without any notebook state. The pipeline is:
#
#     [ ReAct reasoning + signal tools ]  ->  [ deterministic hard guardrail ]
#
# The ONLY thing added here (not in the notebook) is `assess_stream()`, a
# generator that surfaces every backend step as it happens (each tool call, each
# tool result, the guardrail check, and the final decision) so the app can show
# the user exactly what the agent is doing.
# =============================================================================
from __future__ import annotations

import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional, TypedDict

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

# -----------------------------------------------------------------------------
# Paths & credentials
# -----------------------------------------------------------------------------
# This file lives in <repo>/app/. The repo root holds the .env (GEMINI_API_KEY)
# and data/sample_companies.csv, a small SYNTHETIC company table. Point
# COMPANY_DATA_PATH at your own .csv or .parquet with the same columns to use real data.
_APP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _APP_DIR.parent

# Load the Gemini key from the repo root's .env (git-ignored). We do NOT raise
# on import if it is missing - the app should render a friendly message instead -
# so callers check `api_key_present()` before running an assessment.
load_dotenv(_REPO_ROOT / ".env")
_DATA_PATH = Path(os.getenv("COMPANY_DATA_PATH", _REPO_ROOT / "data" / "sample_companies.csv"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


def api_key_present() -> bool:
    """True if a Gemini API key was found in the environment / .env."""
    return bool(_GEMINI_API_KEY)


# -----------------------------------------------------------------------------
# Demo companies from the synthetic sample, chosen to show the three outcomes.
# -----------------------------------------------------------------------------
DEMO_COMPANIES: dict[str, str] = {
    "SAMPLE_001": "Alcohol - strong traction, healthy status (expect Continue)",
    "SAMPLE_002": "Banking - modest signals, missing retention (expect Review)",
    "SAMPLE_003": "Pets - Out of Business status (expect No-Go via guardrail)",
}

# -----------------------------------------------------------------------------
# Typed output contract  (identical to the notebook)
# -----------------------------------------------------------------------------
class Recommendation(str, Enum):
    """The three allowed credit-triage decisions."""
    CONTINUE = "Continue"
    REVIEW = "Review"
    NO_GO = "No-Go"


class ConfidenceLevel(str, Enum):
    """Evidence strength shown to the analyst - not a probability of default."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class CreditAssessmentOutput(BaseModel):
    """The LLM's raw structured decision (what the model itself produces)."""
    # extra="forbid" makes a hallucinated field fail loudly instead of leaking in.
    model_config = ConfigDict(extra="forbid")
    recommendation: Recommendation
    confidence: ConfidenceLevel
    rationale: str = Field(min_length=20, max_length=800)


class CompanyProfile(BaseModel):
    """The 15 source fields the agent is permitted to reason over."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    CompanyID: str
    SalesOfMainProduct: int = Field(ge=0)
    SalesOfOtherProduct: int = Field(ge=0)
    monthly_budget: int | None = Field(default=None, alias="Monthly budget")
    PrimaryType: str
    YearFounded: int | None = None
    CompanyStatus: str | None = None
    OriginCity: str | None = None
    OriginCountry: str | None = None
    Investments: int = Field(ge=0)
    TodaysClients: int = Field(ge=0)
    ReturningClient: int | None = Field(default=None, ge=0)
    TotalActiveClients: int | None = Field(default=None, ge=0)
    ClientsInTheLast6Months: int | None = Field(default=None, ge=0)
    ClientsInTheLast12Months: int | None = Field(default=None, ge=0)
    TotalVisitorsInTheLast6Months: int | None = Field(default=None, ge=0)
    TotalVisitorsInTheLast12Months: int | None = Field(default=None, ge=0)


# The exact source columns the agent may see (raw, auditable values only).
PROMPT_SOURCE_COLUMNS = [
    "CompanyID", "SalesOfMainProduct", "SalesOfOtherProduct", "Monthly budget",
    "PrimaryType", "YearFounded", "CompanyStatus", "OriginCity", "OriginCountry",
    "Investments", "TodaysClients", "ReturningClient", "TotalActiveClients",
    "ClientsInTheLast6Months", "ClientsInTheLast12Months",
    "TotalVisitorsInTheLast6Months", "TotalVisitorsInTheLast12Months",
]

# -----------------------------------------------------------------------------
# Data loading (lazy singletons so import is cheap and Streamlit reruns are fast)
# -----------------------------------------------------------------------------
_company_data: pd.DataFrame | None = None
_sector_benchmarks: dict | None = None

BENCHMARK_METRICS = ["SalesOfMainProduct", "TodaysClients"]
ADVERSE_STATUSES = {"Out of Business", "Not Making New Products", "Reducing Activity"}
GUARDRAIL_MIN_CLIENTS = 2


def _load_company_data() -> pd.DataFrame:
    """Load the company table once (.csv or .parquet) and apply the same visitor-column rename the
    notebook uses (so the customer-momentum tool finds the expected fields)."""
    if _DATA_PATH.suffix.lower() == ".csv":
        df = pd.read_csv(_DATA_PATH)
    else:
        df = pd.read_parquet(_DATA_PATH, engine="pyarrow")
    df = df.rename(columns={
        "TotalClientsInTheLast7Days": "TotalVisitorsInTheLast7Days",
        "TotalClientsInTheLast6Months": "TotalVisitorsInTheLast6Months",
        "TotalClientsInTheLast12Months": "TotalVisitorsInTheLast12Months",
    })
    return df


def get_company_data() -> pd.DataFrame:
    """Cached accessor for the company table."""
    global _company_data
    if _company_data is None:
        _company_data = _load_company_data()
    return _company_data


def _get_sector_benchmarks() -> dict:
    """Per-PrimaryType average of the two benchmark metrics (peer comparison)."""
    global _sector_benchmarks
    if _sector_benchmarks is None:
        df = get_company_data()
        _sector_benchmarks = (
            df.groupby("PrimaryType")[BENCHMARK_METRICS].mean().round(2).to_dict(orient="index")
        )
    return _sector_benchmarks


def _lookup_row(company_id: str) -> pd.Series:
    """Resolve a CompanyID to its single row, or raise a clear error."""
    matches = get_company_data().loc[get_company_data()["CompanyID"] == company_id]
    if matches.empty:
        raise KeyError(f"CompanyID '{company_id}' not found in {_DATA_PATH.name}.")
    return matches.iloc[0]


def _clean(value):
    """Convert pandas NaN to None so nothing fabricated is ever reported."""
    return None if pd.isna(value) else value


def get_profile(company_id: str) -> dict:
    """Return the 15 permitted source fields for display in the UI (NaN -> None)."""
    row = _lookup_row(company_id)
    cleaned = {c: (None if pd.isna(row[c]) else row[c]) for c in PROMPT_SOURCE_COLUMNS}
    return CompanyProfile.model_validate(cleaned).model_dump(by_alias=True)


# -----------------------------------------------------------------------------
# Deterministic hard guardrail (identical policy to the notebook)
# -----------------------------------------------------------------------------
def check_hard_guardrails(row: pd.Series) -> tuple[bool, str | None]:
    """Returns (triggered, pipe-joined reason codes). Either rule forces No-Go:
      1. financial_activity_minimum_clients : zero product sales AND TodaysClients <= 2
      2. adverse_company_status             : out-of-business / not-making-products /
                                              reducing-activity
    """
    reasons: list[str] = []
    main = _clean(row.get("SalesOfMainProduct")) or 0
    other = _clean(row.get("SalesOfOtherProduct")) or 0
    clients = _clean(row.get("TodaysClients"))
    if (main + other) == 0 and clients is not None and clients <= GUARDRAIL_MIN_CLIENTS:
        reasons.append("financial_activity_minimum_clients")
    if _clean(row.get("CompanyStatus")) in ADVERSE_STATUSES:
        reasons.append("adverse_company_status")
    return (bool(reasons), "|".join(reasons) if reasons else None)


# -----------------------------------------------------------------------------
# LLM provider + signal tools + ReAct agent (built lazily on first use)
# -----------------------------------------------------------------------------
_react_agent = None  # cached compiled ReAct agent (the v2 reasoning half)


def _make_llm(temperature: float = 0.1):
    """Build the single Gemini chat model that powers the agent."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    if not _GEMINI_API_KEY:
        raise RuntimeError("No Gemini API key. Add GEMINI_API_KEY to the .env file at the repo root.")
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL, temperature=temperature, google_api_key=_GEMINI_API_KEY,
    )


def _build_tools():
    """Define the six signal tools (same slices of the profile as the notebook)."""
    from langchain_core.tools import tool

    @tool
    def profile_tool(company_id: str) -> str:
        """Descriptive profile: sector, founding year, status, origin, monthly budget.
        monthly_budget is reported operating scale, NOT verified cash/repayment capacity."""
        row = _lookup_row(company_id)
        return json.dumps({
            "CompanyID": company_id,
            "PrimaryType": _clean(row.get("PrimaryType")),
            "YearFounded": _clean(row.get("YearFounded")),
            "CompanyStatus": _clean(row.get("CompanyStatus")),
            "OriginCity": _clean(row.get("OriginCity")),
            "OriginCountry": _clean(row.get("OriginCountry")),
            "monthly_budget": _clean(row.get("Monthly budget")),
        }, default=str)

    @tool
    def commercial_traction_tool(company_id: str) -> str:
        """Commercial traction: main/other product sales counts and investments received.
        Sales are UNIT COUNTS, not monetary revenue, margin, or cash flow."""
        row = _lookup_row(company_id)
        return json.dumps({
            "SalesOfMainProduct": _clean(row.get("SalesOfMainProduct")),
            "SalesOfOtherProduct": _clean(row.get("SalesOfOtherProduct")),
            "Investments": _clean(row.get("Investments")),
        }, default=str)

    @tool
    def customer_momentum_tool(company_id: str) -> str:
        """Customer momentum: current/returning/active clients and 6/12-month client &
        visitor counts. These are counts, not revenue or payment behaviour."""
        row = _lookup_row(company_id)
        return json.dumps({
            "TodaysClients": _clean(row.get("TodaysClients")),
            "ReturningClient": _clean(row.get("ReturningClient")),
            "TotalActiveClients": _clean(row.get("TotalActiveClients")),
            "ClientsInTheLast6Months": _clean(row.get("ClientsInTheLast6Months")),
            "ClientsInTheLast12Months": _clean(row.get("ClientsInTheLast12Months")),
            "TotalVisitorsInTheLast6Months": _clean(row.get("TotalVisitorsInTheLast6Months")),
            "TotalVisitorsInTheLast12Months": _clean(row.get("TotalVisitorsInTheLast12Months")),
        }, default=str)

    @tool
    def business_health_tool(company_id: str) -> str:
        """Recorded business status and whether it is ADVERSE (out of business, not making
        new products, reducing activity). Missing status is uncertainty, not health."""
        row = _lookup_row(company_id)
        status = _clean(row.get("CompanyStatus"))
        return json.dumps({
            "CompanyStatus": status,
            "is_adverse_status": bool(status in ADVERSE_STATUSES),
        }, default=str)

    @tool
    def peer_benchmark_tool(company_id: str) -> str:
        """Compare the company's key metrics to the sector (PrimaryType) average. A ratio
        > 1 is above the sector average, < 1 below. Averages are counts, not revenue."""
        row = _lookup_row(company_id)
        sector = _clean(row.get("PrimaryType"))
        benchmarks = _get_sector_benchmarks().get(sector, {})
        comparison = {}
        for metric in BENCHMARK_METRICS:
            value = _clean(row.get(metric))
            avg = benchmarks.get(metric)
            ratio = round(value / avg, 2) if (value is not None and avg not in (None, 0)) else None
            comparison[metric] = {"company": value, "sector_average": avg, "vs_sector_ratio": ratio}
        return json.dumps({"PrimaryType": sector, "comparison": comparison}, default=str)

    @tool
    def guardrail_check_tool(company_id: str) -> str:
        """MANDATORY hard-guardrail check - call EVERY time. If guardrail_triggered is true
        the FINAL recommendation MUST be No-Go. Rules: (1) zero product sales AND
        TodaysClients <= 2; (2) adverse company status."""
        triggered, reason = check_hard_guardrails(_lookup_row(company_id))
        return json.dumps({"guardrail_triggered": triggered, "guardrail_reason": reason}, default=str)

    return [
        profile_tool, commercial_traction_tool, customer_momentum_tool,
        business_health_tool, peer_benchmark_tool, guardrail_check_tool,
    ]


# The v2 system prompt = base LangGraph instructions + the confidence rubric that
# calibrates confidence to evidence completeness (the notebook's final version).
_BASE_PROMPT = (
    "You are a first-pass growth-capital credit assessment assistant.\n"
    "You MUST gather evidence by calling the provided tools before deciding - never guess "
    "from the company id alone. Call profile_tool, commercial_traction_tool, "
    "customer_momentum_tool, and business_health_tool to collect the signals you need. "
    "You may ALSO call peer_benchmark_tool to see how the company compares to the average "
    "for its sector (PrimaryType), which helps judge traction relative to peers.\n"
    "You MUST call guardrail_check_tool EVERY time as a final safety check.\n"
    "Rules:\n"
    "- Reason step by step over the TOOL-RETURNED values only.\n"
    "- The data has no revenue, cash-flow, or payment history, so never claim or infer "
    "those; product sales are unit counts, not revenue.\n"
    "- Treat missing (null) values as uncertainty, not as good or bad news.\n"
    "- An adverse business status is a serious negative signal.\n"
    "- If guardrail_check_tool reports guardrail_triggered=true, your recommendation MUST "
    "be No-Go regardless of every other signal.\n"
    "- Finally return: recommendation (Continue/Review/No-Go), confidence "
    "(low/medium/high), and a 2-4 sentence rationale naming the decisive signals and gaps."
)
_CONFIDENCE_RUBRIC = (
    "\n\nHOW TO SET CONFIDENCE (read carefully):\n"
    "Confidence = how COMPLETE and CONSISTENT the EVIDENCE is - NOT how certain the "
    "decision or a fired guardrail feels. Before choosing, check which of these "
    "DECISION-CRITICAL fields are PRESENT vs MISSING (null): ReturningClient (retention), "
    "YearFounded, the 6- vs 12-month client/visitor trend, product-sales counts, and "
    "TodaysClients.\n"
    "For a company WITHOUT an adverse status / guardrail:\n"
    "  - high: EVERY decision-critical field above is present and the signals agree.\n"
    "  - low: ANY one of those decisive fields is missing/null, OR the record is very thin "
    "(only one or two usable data points), OR the signals contradict. Strong current "
    "traction does NOT rescue confidence when a decisive field (retention, founding year, "
    "or activity trend) is missing.\n"
    "  - medium: only for genuinely borderline cases that are neither fully complete nor "
    "clearly deficient.\n"
    "For an ADVERSE-status or guardrail-triggered company, use the SAME evidence logic - a "
    "fired rule is NEVER high on its own:\n"
    "  - high: a DEFINITIVE terminal status ('Out of Business') on an otherwise complete, "
    "data-rich record (real sales, many clients, retention and founding present).\n"
    "  - medium: a SOFTER adverse status ('Not Making New Products'), OR a definitive "
    "status / financial hard-stop on a SPARSE record.\n"
    "  - low: 'Reducing Activity', or a financial hard-stop where the record is extremely "
    "thin (one or two clients, most fields null).\n"
    "Never report high confidence merely because a guardrail fired or the decision is obvious."
)
SYSTEM_PROMPT_V2 = _BASE_PROMPT + _CONFIDENCE_RUBRIC


def _get_agent():
    """Build the prebuilt ReAct agent once (reasoning + tools + structured output)."""
    global _react_agent
    if _react_agent is None:
        from langgraph.prebuilt import create_react_agent
        _react_agent = create_react_agent(
            _make_llm(temperature=0.1),
            tools=_build_tools(),
            prompt=SYSTEM_PROMPT_V2,
            response_format=CreditAssessmentOutput,
        )
    return _react_agent


# -----------------------------------------------------------------------------
# Transparent streaming run
# -----------------------------------------------------------------------------
def _pretty(content: Any) -> Any:
    """Parse a tool's JSON string back into a dict for nicer display; else pass through."""
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def _message_event(message) -> Optional[dict]:
    """Translate one LangChain message into a UI event, or None if not interesting."""
    cls = type(message).__name__
    # A tool's returned observation.
    if cls == "ToolMessage":
        return {"kind": "tool_result",
                "name": getattr(message, "name", None),
                "content": _pretty(getattr(message, "content", None))}
    # An assistant message that decided to call one or more tools.
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        return {"kind": "tool_calls",
                "calls": [{"name": tc.get("name"), "args": tc.get("args", {})} for tc in tool_calls]}
    # An assistant message carrying plain reasoning text.
    content = getattr(message, "content", None)
    if cls == "AIMessage" and isinstance(content, str) and content.strip():
        return {"kind": "thought", "content": content.strip()}
    return None


def assess_stream(company_id: str) -> Iterator[dict]:
    """Run the v2 agent and yield backend events in order so the UI can show the
    agent's thinking live. Event kinds:
        {"kind": "tool_calls", "calls": [{"name", "args"}, ...]}
        {"kind": "tool_result", "name": str, "content": dict|str}
        {"kind": "thought", "content": str}
        {"kind": "guardrail", "triggered": bool, "reason": str|None,
                              "overrode": bool, "proposed": str|None}
        {"kind": "final", "recommendation": str, "confidence": str, "rationale": str}
    """
    from langchain_core.messages import HumanMessage

    row = _lookup_row(company_id)
    agent = _get_agent()
    inputs = {"messages": [HumanMessage(content=f"Assess CompanyID {company_id}.")]}

    # stream_mode="values" yields the FULL state at each step; we diff the message
    # list to emit only newly-added messages as they appear.
    seen = 0
    final_state: dict | None = None
    for state in agent.stream(inputs, stream_mode="values"):
        final_state = state
        messages = state.get("messages", [])
        for message in messages[seen:]:
            event = _message_event(message)
            if event:
                yield event
        seen = len(messages)

    # The model's structured decision (may be None if it failed to structure).
    structured = final_state.get("structured_response") if final_state else None

    # Re-apply the deterministic guardrail AFTER the model decides (same as the
    # notebook's guardrail_node): it can override the verdict to No-Go, but leaves
    # the model's confidence untouched.
    triggered, reason = check_hard_guardrails(row)
    overrode = False
    proposed = None
    if structured is not None:
        recommendation = structured.recommendation
        confidence = structured.confidence.value
        rationale = structured.rationale
        if triggered and recommendation != Recommendation.NO_GO:
            overrode = True
            proposed = recommendation.value
            recommendation = Recommendation.NO_GO
            rationale = (f"[Hard guardrail fired ({reason}); model proposed {proposed}.] " + rationale)[:800]
        final_recommendation = recommendation.value
    else:
        final_recommendation, confidence, rationale = (
            "Review", "low", "The model did not return a structured decision; treat as manual review.",
        )

    yield {"kind": "guardrail", "triggered": triggered, "reason": reason,
           "overrode": overrode, "proposed": proposed}
    yield {"kind": "final", "recommendation": final_recommendation,
           "confidence": confidence, "rationale": rationale}


def assess(company_id: str) -> dict:
    """Non-streaming convenience wrapper: run the agent and return the final decision
    plus the collected tool signals (used for tests / non-UI callers)."""
    signals: dict[str, Any] = {}
    final: dict = {}
    for event in assess_stream(company_id):
        if event["kind"] == "tool_result":
            signals[event["name"]] = event["content"]
        elif event["kind"] == "final":
            final = event
    final["signals"] = signals
    return final
