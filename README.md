# Credit Assessment Agent

An LLM agent for first-pass credit triage. Given a company's profile, it gathers evidence through six tools, then returns a structured decision:

- **Recommendation:** Continue / Review / No-Go
- **Confidence:** low / medium / high (how complete the evidence is, not a probability of default)
- **Rationale:** a short plain-English explanation of the factors behind the decision

A deterministic guardrail runs after the model and can override it to No-Go. A Streamlit app shows every tool call and result as it happens, so a reviewer can see why the agent decided what it did.

**Demo video:** coming soon

## How it works

```
company ID -> ReAct agent (LangGraph + Gemini) -> six signal tools -> typed decision -> hard guardrail -> final decision
```

| Tool | What it returns |
|---|---|
| `profile_tool` | Sector, founding year, status, location, budget |
| `commercial_traction_tool` | Product sales and investments |
| `customer_momentum_tool` | Current, returning and active clients, and visitor trends |
| `business_health_tool` | Whether the company status is adverse |
| `peer_benchmark_tool` | Sales and clients compared with the sector average |
| `guardrail_check_tool` | Whether a hard rule applies |

**Guardrail.** Either rule forces No-Go, whatever the model said:

1. No product sales at all and two or fewer current clients
2. An adverse status: out of business, not making new products, or reducing activity

**Output contract.** Decisions are validated with Pydantic (`extra="forbid"`), so a malformed or invented field fails loudly instead of slipping into a decision.

The full write-up (design steps, guardrail choice, evaluation and roadmap) is in [docs/technical-overview.html](docs/technical-overview.html).

## Evaluation

`eval/` holds a 15-case golden set and the results of three versions scored against it: a single-prompt baseline, the first tool-using agent, and the final agent with calibrated confidence. Each case records the expected recommendation, confidence, guardrail outcome and required tools. Company data has been removed from these files.

## Run it

```bash
cd app
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Put your Gemini key in a `.env` file at the repo root:

```
GEMINI_API_KEY=your-key
```

## Data

`data/sample_companies.csv` is a small **synthetic** table: made-up companies in the format the agent expects, so the app runs out of the box. Three of them are set up to show each outcome: `SAMPLE_001` (Continue), `SAMPLE_002` (Review) and `SAMPLE_003` (No-Go through the guardrail).

To use your own data, set `COMPANY_DATA_PATH` to a `.csv` or `.parquet` file with the same columns. Keep real data out of the repo (`.gitignore` excludes `.parquet` files and `data/private/`).
