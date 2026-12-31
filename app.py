"""Streamlit user interface. Run: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from taxpilot.agent import TaxPilotAgent
from taxpilot.legal import ReferenceStore, answer
from taxpilot.llm import LLMClient
from taxpilot.report import save_run, to_excel, to_markdown
from taxpilot.review import DECISIONS, approval_blockers, apply_review, approve
from taxpilot.tools import load_rules, normalise_type

DATA = Path(__file__).resolve().parent / "data"
rules = load_rules()
PAGE = 20  # review records shown at once

st.set_page_config(page_title="TaxPilot AI", page_icon="🧾", layout="wide")
st.title("🧾 TaxPilot AI")
st.caption("Tax analysis and auditing agent. Results are drafts until an accountant approves them.")

with st.sidebar:
    st.header("AI model")
    key = st.text_input("LLM API key (optional)", type="password", help="Leave empty to run in offline rule-based mode.")
    base = st.text_input("Base URL", value="https://generativelanguage.googleapis.com/v1beta/openai")
    model = st.text_input("Model", value="gemini-2.5-flash")
    st.divider()
    use_samples = st.checkbox("Use sample data (data/ folder)", value=True)
llm = LLMClient(api_key=key or None, base_url=base, model=model)

goal = st.text_input("Goal", "Analyze this quarter's invoices, calculate sales and income tax, and flag possible tax errors.")
uploads = st.file_uploader("Upload invoices (.xlsx, .csv, .json, .pdf)", accept_multiple_files=True)


def store(result):
    st.session_state["run"] = (result, save_run(result))


if st.button("▶ Run agent", type="primary", key="run_agent"):
    files = [(u.name, u.getvalue()) for u in uploads or []]
    if use_samples and not files:
        files = [(n, (DATA / n).read_bytes()) for n in ["sample_sales_q4.xlsx", "sample_purchases_q4.csv"]]
    if not files:
        st.error("Upload at least one file or tick 'Use sample data'.")
        st.stop()
    with st.spinner("Agent is working…"):
        store(TaxPilotAgent(llm=llm).run(files, goal))

# Streamlit reruns the script on every click, so the last result is kept in session_state
if "run" in st.session_state:
    result, run_id = st.session_state["run"]
    colour = {"ready_for_approval": "blue", "approved": "green", "needs_review": "orange", "failed": "red"}[result.status]
    st.markdown(f"### Status: :{colour}[{result.status.replace('_', ' ')}]  ·  AI mode: `{result.llm_mode}`  ·  run #{run_id}")
    st.info(result.narrative)

    items = list(result.summary.items())
    for i in range(0, len(items), 4):
        for c, (k, v) in zip(st.columns(4), items[i:i + 4]):
            c.metric(k.replace("_", " ").title() + " (JOD)", f"{v:,.3f}")

    t1, t2, t3, t4 = st.tabs(["📝 Review and approve", "⚠️ Audit findings", "📄 Records", "🧠 Agent trace"])
    with t1:
        queue = result.review_queue
        if not queue.empty and result.summary:
            st.write("Correct each record if needed, choose **include** or **exclude**, then apply.")
            edited = queue.reset_index(drop=True).copy().astype(object)
            edited["decision"] = "pending"
            if len(edited) > PAGE:
                st.caption(f"Showing the first {PAGE} of {len(edited)} records. The rest appear after you apply these.")

            def text(value):
                return "" if pd.isna(value) else str(value)

            for n, row in edited.head(PAGE).iterrows():
                key = f"{run_id}_{n}"
                with st.container(border=True):
                    st.markdown(f"**{text(row['invoice_id']) or 'no ID'}** · {text(row['party'])}  \n{row['issue']}")
                    c = st.columns([1.2, 1.3, 1, 1.3, 1, 1.2])
                    categories = sorted(set(rules["category_to_rate"]) | {text(row["category"]).lower() or "not stated"})
                    types = ["sale", "purchase"]
                    kind = normalise_type(row["type"])
                    if kind not in types:
                        types.insert(0, kind)
                    edited.at[n, "decision"] = c[0].selectbox("Decision", DECISIONS, key=f"decision_{key}")
                    edited.at[n, "invoice_id"] = c[1].text_input("Invoice ID", text(row["invoice_id"]), key=f"id_{key}")
                    edited.at[n, "amount"] = c[2].text_input("Net amount", text(row["amount"]), key=f"amount_{key}")
                    edited.at[n, "category"] = c[3].selectbox(
                        "Category", categories, categories.index(text(row["category"]).lower() or "not stated"), key=f"category_{key}")
                    edited.at[n, "type"] = c[4].selectbox("Type", types, types.index(kind), key=f"type_{key}")
                    edited.at[n, "date"] = c[5].text_input("Date", text(row["date"]), key=f"date_{key}")
            if st.button("Apply decisions", key="apply"):
                store(apply_review(result, edited, rules))
                st.rerun()
        elif not queue.empty:
            st.write("Too many rows are invalid. Fix the files and run the agent again.")
            st.dataframe(queue.astype(str), width="stretch")
        elif result.summary:
            st.write("No records are waiting.")

        if result.status == "approved":
            st.success(result.steps[-1].result)
        elif result.summary:
            name = st.text_input("Accountant name", key="approver")
            note = st.text_input("Note (required if there is a high-severity finding)", key="note")
            if st.button("Approve draft", key="approve"):
                problems = approval_blockers(result, name, note)
                if problems:
                    st.error(" ".join(problems))
                else:
                    store(approve(result, name, note))
                    st.rerun()
            st.caption("The name is typed, not verified. Approval does not file or pay anything.")
    with t2:
        if result.findings:
            st.dataframe(pd.DataFrame(result.findings), width="stretch", hide_index=True)
        else:
            st.write("No findings.")
    with t3:
        if not result.records.empty:
            cols = [c for c in ["invoice_id", "date", "type", "party", "category", "amount", "rate", "calc_tax"] if c in result.records]
            st.dataframe(result.records[cols].astype(str), width="stretch", hide_index=True)
        else:
            st.write("No records.")
    with t4:
        icons = {"observe": "👁️", "plan": "🗺️", "act": "🛠️", "verify": "✅", "escalate": "🙋", "recover": "🔁", "review": "🧑‍💼"}
        for s in result.steps:
            line = f"{icons.get(s.stage, '•')} **{s.stage.upper()}** – {s.action}: {s.result}"
            st.markdown(line if s.ok else f":orange[{line}]")

    c1, c2 = st.columns(2)
    c1.download_button("⬇ Excel report", to_excel(result), "taxpilot_report.xlsx")
    c2.download_button("⬇ Markdown report", to_markdown(result), "taxpilot_report.md")

st.divider()
st.subheader("⚖️ Ask about Jordanian tax rules")
question = st.text_input("Question (English or Arabic)", key="question")
if question:
    refs = ReferenceStore()
    reply = answer(question, refs, llm)
    st.write(reply["text"])
    for r in reply["references"]:
        st.markdown(f"- **[{r['id']}]** [{r['title']}]({r['url']}), {r['place']}")
    st.caption(f"Mode: {reply['mode']}. References checked on {refs.checked_on}; confirm with the source before relying on them.")
