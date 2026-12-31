# TaxPilot AI

AI-powered tax analysis and auditing agent for companies and accountants.
The agent reads invoice files, validates them, removes duplicates, calculates sales and income tax with
exact decimal arithmetic, audits the records for risks, and sends anything uncertain to the accountant.
**It never files taxes or makes payments.**

Team: Mohammed Baarah · Raghad Abu Awad · Ahmad Alhwawshah

## How the agent works

```
Upload → Extract → Validate → Remove duplicates → Classify (rule store + LLM) → Calculate tax → Audit → Verify → Human review → Report
```

Each run follows an **Observe → Plan → Act → Verify → Escalate** loop:

| Stage | What happens |
|---|---|
| Observe | Reads every uploaded file (.xlsx / .csv / .json / .pdf). A broken file is skipped, the rest continue. |
| Plan | The LLM turns the user's goal into tasks (`sales_tax`, `income_tax`, `audit`). Without an LLM, a keyword planner does it. |
| Act | Calls deterministic tools: validation, duplicate detection, classification, Decimal tax calculation, audit rules. |
| Verify | LLM outputs are checked: categories must exist in the rule store, numbers in the AI summary must match calculated values, totals are cross-checked. |
| Escalate | Invalid, duplicate, conflicting or unverified records go to a review queue; status is `needs_review` or `ready_for_approval`. |
| Review | The accountant corrects, includes or excludes each queued record. Totals are recalculated, then the draft can be approved by name. |

## Error handling and recovery

- Unsupported or corrupt file → clear error, file skipped, workflow continues.
- No readable file, or more than 50% invalid rows → agent stops before calculating.
- LLM timeout / rate limit → 3 attempts with back-off, then automatic switch to rule-based mode.
- LLM returns invalid JSON, an unknown category or an invented number → output rejected, record sent to review.

## Run it

```bash
pip install -r requirements.txt
python data/make_sample_data.py      # creates the synthetic demo files
streamlit run app.py                 # user interface  → http://localhost:8501
uvicorn api:app --reload             # REST API        → http://127.0.0.1:8000/docs
pytest -q                            # 37 automated tests
```

### Optional: connect a real LLM

Works with any OpenAI-compatible endpoint. Default is Google Gemini (free key from Google AI Studio):

```bash
export LLM_API_KEY="your-key"
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai"   # or https://api.groq.com/openai/v1
export LLM_MODEL="gemini-2.5-flash"
```

You can also paste the key in the Streamlit sidebar. Without a key the agent runs fully offline.

## Project structure

```
taxpilot/
  extract.py   file-format routing and column normalisation
  tools.py     validation, duplicates, classification, Decimal tax calculation, audit rules
  llm.py       OpenAI-compatible LLM client with retries
  agent.py     Observe-Plan-Act-Verify-Escalate orchestration
  pdf.py       PDF invoices: tables or labelled fields
  legal.py     retrieval over sourced tax references (RAG) with citation checks
  review.py    accountant decisions, recalculation and approval
  report.py    Excel / Markdown reports + SQLite run history (audit trail)
data/
  tax_rules.json        versioned rule store
  tax_references.json   paraphrased references with source links
  make_sample_data.py   synthetic invoices with deliberate errors
app.py   Streamlit UI       api.py   FastAPI backend       tests/   pytest suite
```

## Demo scenario (sample data)

14 invoices for Q4 2026 → 2 invalid rows, 1 exact duplicate (6,000 JOD overcount prevented), 1 unknown
category, 7 audit findings (1 high: stated tax 900 vs calculated 960). Net sales tax payable: **1,008.000 JOD**.
Estimated income tax 2,770.000 JOD plus 1% national contribution 138.500 JOD.
Upload `data/sample_invoice.pdf` to try PDF reading.

## Current limitations

- The 16%, 4%, export and 20% + 1% rates were checked on 2026-12-31 (sources in `tax_references.json`). Which category belongs to which schedule (`basic_food` at 4%, `medical` and `education` exempt) is **not verified**.
- Income tax is an estimate for most sectors, based only on sales minus purchases.
- The references are 12 short paraphrases, not the full law. A tax professional must confirm them.
- Scanned PDFs (OCR) and Arabic PDFs are not supported.
- The approver's name is typed, not authenticated. The API has no authentication either.
- SQLite is used instead of PostgreSQL, and a hand-written loop instead of LangGraph.
- Tested with synthetic data only.
