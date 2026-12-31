"""PDF invoice extraction (digital PDFs with selectable text; scanned images need OCR and are rejected).

Two layouts are supported:
1. a table whose header row matches our columns (many invoices in one file)
2. one invoice per page with labelled fields such as "Invoice No: P-2006"
"""
from __future__ import annotations

import io
import re

import pandas as pd
import pdfplumber

NUMBER = r"(-?[\d,]+(?:\.\d+)?)"
CURRENCY = r"(?:JOD|JD)?\s*"
# The grand total is deliberately not read: it includes tax and must not be used as the net amount.
LABELS = {
    "invoice_id": r"^\s*invoice\s*(?:no|number|id|#)\.?\s*[:#]?\s*([\w\-/]+)",
    "date": r"^\s*(?:invoice\s*)?date\s*[:]?\s*([\d/\-.]+)",
    "type": r"^\s*type\s*[:]?\s*(sale|purchase)\b",
    "party": r"^\s*(?:supplier|customer|vendor)(?:\s*name)?\s*:\s*(.+?)\s*$",
    "party_tax_id": r"^\s*(?:supplier\s*|customer\s*)?tax\s*(?:id|number|no)\.?\s*:\s*([\w\-]+)",
    "category": r"^\s*category\s*:\s*(.+?)\s*$",
    "amount": rf"^\s*(?:sub\s*-?total|net\s*amount|amount\s*before\s*tax)\s*[:]?\s*{CURRENCY}{NUMBER}",
    "stated_tax": rf"^\s*(?:sales\s*tax|tax\s*amount|gst|vat)\s*(?:\(?\s*\d+(?:\.\d+)?\s*%\s*\)?)?\s*[:]?\s*{CURRENCY}{NUMBER}\s*(?:JOD|JD)?\s*$",
}


def _from_text(text: str) -> dict | None:
    row = {}
    for field, pattern in LABELS.items():
        match = re.search(pattern, text, re.I | re.M)
        row[field] = match.group(1).strip() if match else None
    if not row["invoice_id"]:
        return None
    if row["type"] is None and re.search(r"^\s*supplier\s*(?:name)?\s*:", text, re.I | re.M):
        row["type"] = "purchase"
    row["category"] = row["category"] or "not stated"
    return row


def read_pdf(source, normalise) -> pd.DataFrame:
    """`normalise` maps raw headers to our schema and raises if required columns are missing."""
    data = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    tables, rows, unread, has_text = [], [], [], False
    with pdfplumber.open(data) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            has_text = has_text or bool(text.strip())
            found = False
            for table in page.extract_tables():
                if len(table) < 2:
                    continue
                frame = pd.DataFrame(table[1:], columns=[str(c or "").replace("\n", " ") for c in table[0]])
                try:
                    tables.append(normalise(frame.replace("", None)))
                    found = True
                except ValueError:
                    continue  # another kind of table, e.g. line items
            if not found:
                row = _from_text(text)
                if row:
                    rows.append(row)
                else:
                    unread.append(number)
    if not has_text:
        raise ValueError("no selectable text – this looks like a scanned PDF, which needs OCR")
    if not tables and not rows:
        raise ValueError("no invoice table or labelled invoice fields found")
    if unread:
        # never drop pages silently: each unread page becomes a row that fails validation
        rows += [{"invoice_id": f"unread PDF page {n}"} for n in unread]
    if rows:
        tables.append(normalise(pd.DataFrame(rows, columns=list(LABELS))))
    return pd.concat(tables, ignore_index=True)
