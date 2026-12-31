"""Deterministic tax tools the agent can call. Every tool returns (result, log_message)."""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from .legal import ReferenceStore, cite

RULES_PATH = Path(__file__).resolve().parent.parent / "data" / "tax_rules.json"
THREE_PLACES = Decimal("0.001")
REFERENCES = ReferenceStore()

# Arabic invoice types mapped to the two values the tools use
TYPE_ALIASES = {"مبيعات": "sale", "بيع": "sale", "مشتريات": "purchase", "شراء": "purchase"}


def normalise_type(value) -> str:
    text = str(value).strip().lower()
    return TYPE_ALIASES.get(text, text)


def load_rules(path: str | Path = RULES_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def to_decimal(value) -> Decimal | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        number = Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None  # reject "NaN" and "Infinity"


def money(value: Decimal) -> Decimal:
    return value.quantize(THREE_PLACES, rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------- validation (challenge 02)
def validate(df: pd.DataFrame, rules: dict, allow_negative: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split records into valid rows and a review queue with a reason for each rejected row."""
    reasons = []
    for _, row in df.iterrows():
        problems = []
        amount = to_decimal(row["amount"])
        if amount is None:
            problems.append("missing or non-numeric amount")
        elif amount < 0 and not allow_negative:
            problems.append("negative amount (credit note? needs review)")
        if pd.isna(row["invoice_id"]) or str(row["invoice_id"]).strip() == "":
            problems.append("missing invoice ID")
        if normalise_type(row["type"]) not in ("sale", "purchase"):
            problems.append(f"unknown type '{row['type']}'")
        if pd.isna(pd.to_datetime(row["date"], errors="coerce")):
            problems.append("invalid date")
        reasons.append("; ".join(problems))
    df = df.copy()
    df["issue"] = reasons
    valid = df[df["issue"] == ""].drop(columns="issue").copy()
    review = df[df["issue"] != ""].copy()
    valid["type"] = valid["type"].map(normalise_type)
    valid["category"] = valid["category"].astype(str).str.strip().str.lower()
    return valid, review, f"{len(valid)} records accepted, {len(review)} sent to review"


# ---------------------------------------------------------------- duplicates (challenge 04)
def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Exact copies are removed. Same invoice ID + party with different content is flagged, not guessed."""
    key = ["invoice_id", "date", "type", "party", "category", "amount"]
    exact_mask = df.duplicated(subset=key, keep="first")
    exact = df[exact_mask].copy()
    exact["issue"] = "exact duplicate removed"
    kept = df[~exact_mask].copy()

    conflict_mask = kept.duplicated(subset=["invoice_id", "party", "type"], keep=False)
    conflicts = kept[conflict_mask].copy()
    conflicts["issue"] = "same invoice ID with different details – conflicting copies"
    kept = kept[~conflict_mask]

    overcount = sum(((to_decimal(a) or Decimal(0)) for a in exact["amount"]), Decimal(0))
    msg = (f"{len(exact)} exact duplicates removed (prevented {money(overcount)} overcount), "
           f"{len(conflicts)} conflicting records sent to review")
    return kept, pd.concat([exact, conflicts]), msg


# ---------------------------------------------------------------- tax calculation (challenge 03)
def classify(df: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the rate key from the versioned rule store. Unknown categories go to the agent/LLM step."""
    df = df.copy()
    df["rate_key"] = df["category"].map(rules["category_to_rate"])
    known = df[df["rate_key"].notna()].copy()
    unknown = df[df["rate_key"].isna()].copy()
    return known, unknown


def calculate_tax(df: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, dict, str]:
    df = df.copy()
    rates = rules["sales_tax"]
    df["rate"] = df["rate_key"].map(lambda k: Decimal(str(rates[k])))
    df["amount_d"] = df["amount"].map(to_decimal)
    df["calc_tax"] = [money(a * r) for a, r in zip(df["amount_d"], df["rate"])]

    sales = df[df["type"] == "sale"]
    purchases = df[df["type"] == "purchase"]
    total_sales = money(sum(sales["amount_d"], Decimal(0)))
    total_purchases = money(sum(purchases["amount_d"], Decimal(0)))
    output_tax = money(sum(sales["calc_tax"], Decimal(0)))
    input_tax = money(sum(purchases["calc_tax"], Decimal(0)))
    profit = total_sales - total_purchases
    income_rate = Decimal(str(rules["income_tax"]["corporate_rate"]))
    income_tax = money(max(profit, Decimal(0)) * income_rate)
    contribution = money(max(profit, Decimal(0)) * Decimal(str(rules["income_tax"].get("national_contribution_rate", 0))))

    summary = {
        "total_sales": total_sales,
        "total_purchases": total_purchases,
        "output_sales_tax": output_tax,
        "input_sales_tax": input_tax,
        "net_sales_tax_payable": money(output_tax - input_tax),
        "estimated_profit": money(profit),
        "estimated_income_tax": income_tax,
        "estimated_national_contribution": contribution,
    }
    msg = f"Net sales tax payable {summary['net_sales_tax_payable']} {rules['currency']}"
    return df, summary, msg


# ---------------------------------------------------------------- auditing
def audit(df: pd.DataFrame, rules: dict) -> tuple[list[dict], str]:
    """Rule-based risk checks on the calculated records."""
    findings = []
    cfg = rules["audit"]
    for _, row in df.iterrows():
        inv = row["invoice_id"]
        stated = to_decimal(row.get("stated_tax"))
        if stated is not None and abs(stated - row["calc_tax"]) > Decimal("0.01"):
            findings.append({"invoice_id": inv, "severity": "high",
                             "law_query": "standard rate stated tax calculated",
                             "finding": f"Stated tax {stated} differs from calculated {row['calc_tax']}"})
        if row["amount_d"] >= cfg["large_invoice_threshold"]:
            findings.append({"invoice_id": inv, "severity": "medium",
                             "law_query": "invoice supporting documents records",
                             "finding": f"Large invoice ({row['amount_d']}) – confirm supporting documents"})
        if row["amount_d"] >= cfg["round_amount_min"] and row["amount_d"] % 1000 == 0:
            findings.append({"invoice_id": inv, "severity": "low",
                             "finding": "Exact round amount – common pattern in estimated or fabricated entries"})
        if row["type"] == "purchase" and (pd.isna(row.get("party_tax_id")) or str(row.get("party_tax_id")).strip() == ""):
            findings.append({"invoice_id": inv, "severity": "medium",
                             "law_query": "invoice supplier tax id missing",
                             "finding": "Purchase without supplier tax ID – input tax may not be deductible"})
    for f in findings:
        hits = REFERENCES.search(f.pop("law_query"), k=1) if "law_query" in f else []
        f["reference"] = cite(hits[0]) if hits else ""
    return findings, f"{len(findings)} audit findings"
