"""Accountant step: correct or exclude queued records, recalculate, then approve the draft."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import pandas as pd

from . import tools
from .agent import AgentResult, Step, plain_narrative, select_figures

DECISIONS = ["pending", "include", "exclude"]
KEY = ["invoice_id", "party", "type"]
BASE = ["invoice_id", "date", "type", "party", "category", "amount", "party_tax_id", "stated_tax", "source_file"]


def _key(row) -> tuple:
    return (str(row["invoice_id"]).strip().lower(), str(row["party"]).strip().lower(), tools.normalise_type(row["type"]))


def apply_review(result: AgentResult, edited: pd.DataFrame, rules: dict) -> AgentResult:
    """`edited` is the review queue plus a `decision` column. Included rows are checked again."""
    if not result.summary:
        raise ValueError("The run stopped before calculation. Fix the files and run the agent again.")
    steps = list(result.steps)
    accepted, waiting, excluded = [], [], 0
    seen = {_key(r) for _, r in result.records.iterrows()}
    for _, row in edited.iterrows():
        row = row.copy()
        decision = row.pop("decision")
        if decision == "exclude":
            excluded += 1
            steps.append(Step("review", f"Excluded {row['invoice_id']}", str(row["issue"])))
            continue
        if decision == "include":
            # a negative amount is allowed here: the accountant has confirmed it is a credit note
            ok, bad, _ = tools.validate(pd.DataFrame([row.drop("issue")]), rules, allow_negative=True)
            problem = None
            if ok.empty:
                problem = bad.iloc[0]["issue"]
            elif ok.iloc[0]["category"] not in rules["category_to_rate"]:
                problem = f"unknown category '{ok.iloc[0]['category']}'"
            elif _key(row) in seen:
                problem = "already in the records – including it would count it twice"
            if problem is None:
                seen.add(_key(row))
                accepted.append(ok.iloc[0])
                steps.append(Step("review", f"Included {row['invoice_id']}",
                                  f"amount {row['amount']}, category {ok.iloc[0]['category']}"))
                continue
            row["issue"] = problem
            steps.append(Step("review", f"Could not include {row['invoice_id']}", problem, ok=False))
        waiting.append(row)

    base = pd.DataFrame([r[BASE] for _, r in result.records.iterrows()] + [r[BASE] for r in accepted], columns=BASE)
    known, _ = tools.classify(base, rules)
    records, summary, msg = tools.calculate_tax(known, rules)
    summary = select_figures(summary, result.tasks)
    findings = tools.audit(records, rules)[0] if "audit" in result.tasks else []
    queue = pd.DataFrame(waiting).reset_index(drop=True)
    high = any(f["severity"] == "high" for f in findings)
    steps.append(Step("review", "Recalculated after review", msg))
    return replace(result, steps=steps, records=records, review_queue=queue, summary=summary, findings=findings,
                   narrative=plain_narrative(summary, findings, len(queue), rules["currency"]),
                   status="needs_review" if len(queue) or high else "ready_for_approval")


def approval_blockers(result: AgentResult, name: str, note: str) -> list[str]:
    problems = []
    if result.status == "approved":
        problems.append("This draft is already approved.")
    if not result.summary:
        problems.append("There are no calculated figures to approve.")
    if len(result.review_queue):
        problems.append(f"{len(result.review_queue)} records still need a decision.")
    if not name.strip():
        problems.append("Enter the accountant's name.")
    if any(f["severity"] == "high" for f in result.findings) and not note.strip():
        problems.append("Explain the high-severity findings in the note.")
    return problems


def approve(result: AgentResult, name: str, note: str = "") -> AgentResult:
    problems = approval_blockers(result, name, note)
    if problems:
        raise ValueError(" ".join(problems))
    stamp = f"{datetime.now():%Y-%m-%d %H:%M}"
    step = Step("review", "Draft approved", f"by {name.strip()} on {stamp}" + (f"; note: {note.strip()}" if note.strip() else ""))
    return replace(result, steps=[*result.steps, step], status="approved")
