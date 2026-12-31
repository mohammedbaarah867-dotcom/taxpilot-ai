"""End-to-end and error-handling tests. Run: pytest -q"""
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from taxpilot import report
from taxpilot.agent import TaxPilotAgent
from taxpilot.extract import ExtractionError, read_invoices
from taxpilot.legal import ReferenceStore, answer
from taxpilot.llm import LLMClient, LLMUnavailable
from taxpilot.review import apply_review, approve
from taxpilot.tools import load_rules

DATA = Path(__file__).resolve().parent.parent / "data"
GOAL = "Analyze this quarter's invoices, calculate sales and income tax, and flag possible tax errors."


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DB_PATH", tmp_path / "runs.db")


def sample_files(include_corrupt=False):
    names = ["sample_sales_q4.xlsx", "sample_purchases_q4.csv"] + (["corrupt_file.xlsx"] if include_corrupt else [])
    return [(n, (DATA / n).read_bytes()) for n in names]


class FakeLLM(LLMClient):
    """Scripted LLM used to test the verification gates without a real API key."""
    def __init__(self, replies):
        super().__init__(api_key="fake")
        self.replies = list(replies)

    def chat(self, system, user):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class BrokenLLM(LLMClient):
    def __init__(self):
        super().__init__(api_key="fake")

    def chat(self, system, user):
        raise LLMUnavailable("simulated timeout")


def offline_agent():
    return TaxPilotAgent(llm=LLMClient(api_key=""))


def test_full_workflow_offline():
    r = offline_agent().run(sample_files(), GOAL)
    s = r.summary
    assert s["total_sales"] == Decimal("18000.000")
    assert s["output_sales_tax"] == Decimal("1672.000")
    assert s["input_sales_tax"] == Decimal("664.000")
    assert s["net_sales_tax_payable"] == Decimal("1008.000")
    assert s["estimated_income_tax"] == Decimal("2770.000")
    assert len(r.review_queue) == 4          # missing amount, credit note, duplicate, unknown category
    assert len(r.findings) == 7
    assert any(f["severity"] == "high" and f["invoice_id"] == "S-1005" for f in r.findings)
    assert r.status == "needs_review"


def test_corrupt_file_is_skipped_and_workflow_continues():
    r = offline_agent().run(sample_files(include_corrupt=True), GOAL)
    assert any(s.stage == "recover" and "corrupt_file" in s.action for s in r.steps)
    assert r.summary["net_sales_tax_payable"] == Decimal("1008.000")


def test_unsupported_format_raises():
    with pytest.raises(ExtractionError):
        read_invoices(b"hello", filename="invoice.docx")


def test_no_valid_files_stops_safely():
    r = offline_agent().run([("bad.xlsx", b"junk")], GOAL)
    assert r.status == "failed"


def test_llm_failure_falls_back_to_rules():
    r = TaxPilotAgent(llm=BrokenLLM()).run(sample_files(), GOAL)
    assert "fallback" in r.llm_mode
    assert r.summary["net_sales_tax_payable"] == Decimal("1008.000")


def test_llm_category_verified_against_rule_store():
    # plan ok, classification maps the unknown category to a valid one, summary text uses only real numbers
    llm = FakeLLM(['["sales_tax", "income_tax", "audit"]',
                   '{"training workshops": "education"}',
                   "Net sales tax payable is 1008.000 JOD."])
    r = TaxPilotAgent(llm=llm).run(sample_files(), GOAL)
    assert len(r.review_queue) == 3          # unknown category resolved by verified AI suggestion
    assert any(s.stage == "verify" and "accepted" in s.result for s in r.steps)


def test_llm_invented_category_is_rejected():
    llm = FakeLLM(['["sales_tax", "audit"]', '{"training workshops": "luxury_goods"}', "ok"])
    r = TaxPilotAgent(llm=llm).run(sample_files(), GOAL)
    assert any("not verified" in str(i) for i in r.review_queue["issue"])


def test_llm_summary_with_invented_number_is_rejected():
    llm = FakeLLM(['["sales_tax", "income_tax", "audit"]', '{}', "Net tax payable is 99999 JOD."])
    r = TaxPilotAgent(llm=llm).run(sample_files(), GOAL)
    assert "99999" not in r.narrative
    assert any("rejected" in s.action for s in r.steps)


def test_goal_drives_plan():
    r = offline_agent().run(sample_files(), "Only calculate the sales tax")
    assert r.tasks == ["sales_tax"]
    assert "estimated_income_tax" not in r.summary
    assert r.findings == []


# ------------------------------------------------------------------ regression tests
HEADER = "invoice_id,date,type,party,party_tax_id,category,amount,stated_tax\n"
CLEAN = (HEADER + "A1,2026-10-01,sale,X,T1,services,1000,160\n"
                  "A2,2026-10-02,sale,Y,T2,services,2000,320\n")


def run_csv(text, goal=GOAL, encoding="utf-8", llm=None):
    agent = TaxPilotAgent(llm=llm) if llm else offline_agent()
    return agent.run([("invoices.csv", text.encode(encoding))], goal)


def test_file_without_duplicates_runs():
    r = run_csv(CLEAN)
    assert r.summary["net_sales_tax_payable"] == Decimal("480.000")
    assert r.status == "ready_for_approval"


def test_infinite_amount_goes_to_review():
    r = run_csv(CLEAN + "A3,2026-10-03,sale,Z,T3,services,inf,0\n")
    assert list(r.review_queue["invoice_id"]) == ["A3"]


def test_blank_type_column_does_not_crash():
    r = run_csv(HEADER + "A1,2026-10-01,,X,T1,services,1000,160\n")
    assert r.status == "needs_review"


def test_arabic_types_and_windows_encoding():
    text = (HEADER + "A1,2026-10-01,مبيعات,شركة,T1,services,1000,160\n"
                     "P1,2026-10-01,مشتريات,مورد,T2,services,500,80\n")
    r = run_csv(text, encoding="cp1256")
    assert r.summary["net_sales_tax_payable"] == Decimal("80.000")


@pytest.mark.parametrize("reply, accepted", [
    ("Net tax payable is 480 JOD at 16%.", True),
    ("You must pay 99 JOD.", False),
])
def test_summary_numbers_are_checked_by_value(reply, accepted):
    r = run_csv(CLEAN, llm=FakeLLM(['["sales_tax"]', reply]))
    assert (r.narrative == reply) is accepted


def test_results_stay_after_rerun():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(DATA.parent / "app.py"), default_timeout=60).run()
    app.button[0].click().run()
    app.run()  # what a download click triggers
    assert not app.exception
    assert len(app.metric) == 8


# ------------------------------------------------------------------ PDF
def make_pdf(pages, table=None):
    import io
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    for lines in pages:
        for i, line in enumerate(lines):
            pdf.drawString(72, 760 - 24 * i, line)
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def test_labelled_pdf_uses_net_amount_not_total():
    row = read_invoices((DATA / "sample_invoice.pdf").read_bytes(), "sample_invoice.pdf").iloc[0]
    assert (row["invoice_id"], row["type"], row["amount"], row["stated_tax"]) == ("P-2006", "purchase", "1,250.000", "200.000")
    assert row["party_tax_id"] == "TX-77310"


def test_table_pdf():
    import io
    from reportlab.platypus import SimpleDocTemplate, Table
    buf = io.BytesIO()
    rows = [line.split(",") for line in CLEAN.strip().split("\n")]
    SimpleDocTemplate(buf).build([Table(rows, style=[("GRID", (0, 0), (-1, -1), 1, "black")])])
    r = offline_agent().run([("list.pdf", buf.getvalue())], GOAL)
    assert r.summary["net_sales_tax_payable"] == Decimal("480.000")


def test_scanned_pdf_is_rejected_with_reason():
    with pytest.raises(ExtractionError, match="OCR"):
        read_invoices(make_pdf([[]]), "scan.pdf")


def test_unread_pdf_page_goes_to_review():
    good = ["Supplier: X", "Supplier Tax ID: T1", "Invoice No: P1", "Date: 2026-10-01", "Category: services", "Subtotal: 100"]
    r = offline_agent().run([("two.pdf", make_pdf([good, ["Terms and conditions"]]))], GOAL)
    assert list(r.review_queue["invoice_id"]) == ["unread PDF page 2"]


# ------------------------------------------------------------------ accountant review
def decide(result, choices, **changes):
    edited = result.review_queue.copy()
    edited["decision"] = [choices.get(i, "pending") for i in edited["invoice_id"]]
    for invoice, values in changes.items():
        for col, value in values.items():
            edited[col] = edited[col].astype(object)
            edited.loc[edited["invoice_id"] == invoice.replace("_", "-"), col] = value
    return apply_review(result, edited, load_rules())


def test_review_then_approval():
    r = offline_agent().run(sample_files(), GOAL)
    r = decide(r, {"S-1008": "include", "P-2005": "include", "S-1005": "exclude", "S-1007": "include"},
               S_1008={"amount": "1000"}, S_1007={"category": "education"})
    assert r.review_queue.empty
    assert r.summary["output_sales_tax"] == Decimal("1832.000")   # 1672 + 160
    assert r.summary["input_sales_tax"] == Decimal("640.000")     # 664 - 24 credit note
    with pytest.raises(ValueError, match="note"):
        approve(r, "Raghad")                                      # S-1005 is still a high finding
    assert approve(r, "Raghad", "Supplier will reissue S-1005").status == "approved"


def test_duplicate_cannot_be_included_twice():
    r = decide(offline_agent().run(sample_files(), GOAL), {"S-1005": "include"})
    assert r.summary["net_sales_tax_payable"] == Decimal("1008.000")
    assert "twice" in " ".join(r.review_queue["issue"])


def test_cannot_approve_with_pending_records():
    with pytest.raises(ValueError, match="need a decision"):
        approve(offline_agent().run(sample_files(), GOAL), "Raghad", "note")


# ------------------------------------------------------------------ sourced references
@pytest.mark.parametrize("question, expected", [
    ("What is the sales tax rate for exports?", "GST-7A"),
    ("Can I deduct input tax on purchases?", "GST-19C"),
    ("When is the sales tax return filing period?", "GST-16"),
    ("كم ضريبة الدخل على الشركات؟", "DEL-CIT"),
    ("هل الصادرات معفاة؟", "GST-7A"),
    ("كيف أخصم ضريبة المشتريات؟", "GST-19C"),
])
def test_retrieval(question, expected):
    assert expected in [r["id"] for r in ReferenceStore().search(question)]


def test_unrelated_question_gets_no_answer():
    assert answer("Who won the football match?", ReferenceStore(), LLMClient(api_key=""))["mode"] == "none"


@pytest.mark.parametrize("reply, mode", [
    ("Exports are zero-rated [GST-7A].", "ai, citations checked"),
    ("Exports are taxed at 9% [GST-7A].", "references only"),
    ("Exports are zero-rated [GST-99].", "references only"),
    ("Exports are zero-rated.", "references only"),
])
def test_ai_answer_needs_real_citation_and_numbers(reply, mode):
    assert answer("Are exports taxed?", ReferenceStore(), FakeLLM([reply]))["mode"] == mode


def test_findings_carry_a_reference():
    r = offline_agent().run(sample_files(), GOAL)
    ref = {f["severity"]: f["reference"] for f in r.findings if f["invoice_id"] in ("S-1005", "P-2003")}
    assert "Article 6(a)" in ref["high"]


def test_api_analyze_and_ask():
    from fastapi.testclient import TestClient
    import api
    client = TestClient(api.app)
    files = [("files", ("sample_invoice.pdf", (DATA / "sample_invoice.pdf").read_bytes()))]
    body = client.post("/analyze", data={"goal": GOAL}, files=files).json()
    assert body["summary"]["input_sales_tax"] == "200.000"
    assert client.get("/ask", params={"question": "input tax deduction"}).json()["references"]


def test_review_and_approval_through_the_interface():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(DATA.parent / "app.py"), default_timeout=60).run()
    app.button(key="run_agent").click().run()
    choices = {"decision_1_0": "include", "decision_1_1": "include", "decision_1_2": "exclude", "decision_1_3": "exclude"}
    for key, value in choices.items():
        app.selectbox(key=key).select(value)
    app.text_input(key="amount_1_0").input("1000")   # S-1008 had no amount
    app.button(key="apply").click().run()
    app.button(key="approve").click().run()
    assert "name" in app.error[0].value
    app.text_input(key="approver").input("Demo")
    app.text_input(key="note").input("S-1005 will be corrected")
    app.button(key="approve").click().run()
    assert not app.exception
    assert "Draft approved" not in app.error and "by Demo" in app.success[0].value
    assert app.metric[2].value == "1,832.000"
