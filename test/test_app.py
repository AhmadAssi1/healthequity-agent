from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from lightgbm import LGBMClassifier
from openai import APIConnectionError, APITimeoutError
from PIL import Image
from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from streamlit.testing.v1 import AppTest

from app import app as web
from app.agent import AuditAgent
from app.llm_config import LLMConfig
from app.tools import AuditToolSession, ToolExecutionError
from evals.offline_provider import OfflineProvider

ENTRY = Path(__file__).resolve().parents[1] / "streamlit_app.py"


@pytest.fixture(autouse=True)
def disable_external_tracking(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


@pytest.fixture
def offline_audit(monkeypatch):
    def create_agent(*, provider, session, llm_config):
        return AuditAgent(provider=OfflineProvider(session), session=session, llm_config=llm_config)

    monkeypatch.setattr(web, "load_llm_config", lambda: LLMConfig(model_name="offline-scripted"))
    monkeypatch.setattr(web, "OpenAIProvider", lambda config: None)
    monkeypatch.setattr(web, "AuditAgent", create_agent)


def test_uploaded_csv_requires_attestation_and_keeps_results_for_the_current_mapping(offline_audit):
    app = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    assert not app.exception
    assert app.header[0].value == "Audit"
    assert not app.file_uploader
    app.checkbox[0].check().run()
    rows = ("0,0,A\n1,1,A\n0,1,B\n1,0,B\n" * 30).encode()
    app.file_uploader[0].upload("audit.csv", b"outcome,prediction,gender\n" + rows).run()
    assert [field.value for field in app.selectbox] == ["outcome", "prediction", None]
    assert app.multiselect[0].value == ["gender"]
    app.button[0].click().run()
    assert not app.exception
    assert app.download_button[0].label == "Download draft PDF (A4)"
    findings, pdf, local, html = app.session_state["uploaded_audit_result"][2]
    assert not local
    assert findings.dataset.row_count == 120
    reader = PdfReader(BytesIO(pdf))
    assert all((float(page.mediabox.width), float(page.mediabox.height)) == pytest.approx(A4)
               for page in reader.pages)
    assert "Fairness Results by Group Attribute" in reader.pages[1].extract_text()
    assert 'class="he-audit-report management embedded"' in html
    assert 'data-label="95% confidence interval"' in html
    assert any(panel.label == "Read full report" for panel in app.expander)
    details = next(panel for panel in app.expander if panel.label == "Detailed audit summary")
    assert not details.proto.expanded
    assert details.text[0].value == findings.summary
    app.run()
    assert app.download_button
    app.selectbox[1].set_value("outcome").run()
    assert not app.download_button
    assert app.error[0].value == "Use a different CSV column for each role."
    app.checkbox[0].uncheck().run()
    assert not app.file_uploader


@pytest.mark.parametrize(
    "contents",
    [
        b"outcome,outcome\n0,1\n",
        b"outcome,prediction,gender\n0,1,\xff\n",
        b"outcome,prediction,gender\n0,1,A\x00B\n",
        b'outcome,prediction,gender\n0,1,"A\n',
        b'outcome,prediction,gender\n0,1,"A"B\n',
        b"outcome,prediction,gender\n0,1,A,extra\n",
        b"outcome,prediction,gender\n0,1,A\n1,0\n",
    ],
    ids=["duplicate-header", "invalid-utf8", "nul", "unclosed-quote", "invalid-quote",
         "extra-field", "short-row"],
)
def test_unreadable_csv_is_rejected_before_showing_the_mapping_controls(contents):
    app = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    app.checkbox[0].check().run()
    app.file_uploader[0].upload("invalid.csv", contents).run()
    assert not app.exception
    assert app.error[0].value.startswith("Upload a readable UTF-8 CSV")
    assert not app.selectbox


def test_upload_rejects_oversized_payload_before_parsing(monkeypatch):
    monkeypatch.setattr(web, "MAX_UPLOAD_MIB", 1)
    parse = Mock(side_effect=AssertionError("An oversized CSV must not be parsed"))
    monkeypatch.setattr(web, "load_data", parse)
    app = AppTest.from_file(str(ENTRY)).run()
    app.checkbox[0].check().run()
    app.file_uploader[0].upload("large.csv", b"a" * (1024**2 + 1)).run()
    assert not app.exception
    assert app.error[0].value == "The CSV must be 1 MB or smaller."
    parse.assert_not_called()


def test_upload_accepts_bom_quoted_multiline_fields_and_empty_lines():
    app = AppTest.from_file(str(ENTRY)).run()
    app.checkbox[0].check().run()
    contents = '\ufeffoutcome,prediction,gender\r\n1,1,"A,\r\nB"\r\n\r\n0,0,\u00e9\r\n'
    app.file_uploader[0].upload("valid.csv", contents.encode("utf-8")).run()
    assert not app.exception and not app.error
    assert app.multiselect[0].value == ["gender"]
    assert any(item.value.startswith("2 rows") for item in app.caption)


def test_audit_limit_is_shared_by_pages_and_expires(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(web, "monotonic", lambda: clock[0])
    monkeypatch.setattr(web, "AUDITS_PER_SESSION", 2)
    audit = Mock(return_value=None)
    monkeypatch.setattr(web, "run_audit", audit)
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from app.app import show_audit, show_demo\n"
        "page = st.radio('Page', ['Demo', 'Audit'])\n"
        "(show_demo if page == 'Demo' else show_audit)()\n"
    ).run()
    app.button[0].click().run()
    clock[0] += 1
    app.button[0].click().run()
    assert audit.call_count == 2

    app.radio[0].set_value("Audit").run()
    app.checkbox[0].check().run()
    app.file_uploader[0].upload("audit.csv", b"outcome,prediction,gender\n0,1,A\n").run()
    app.button[0].click().run()
    assert not app.exception
    assert "This session allows 2 audits every 10 minutes" in app.warning[0].value
    assert audit.call_count == 2

    clock[0] = 100 + web.AUDIT_WINDOW_MINUTES * 60
    app.button[0].click().run()
    assert not app.warning and not app.exception
    assert audit.call_count == 3


def test_upload_without_predictions_trains_and_reports_on_held_out_rows(monkeypatch):
    fit = LGBMClassifier.fit
    predict = LGBMClassifier.predict_proba
    rows_seen = {}

    def record_fit(model, frame, outcome):
        rows_seen["train"] = set(frame.index)
        return fit(model, frame, outcome)

    def record_predict(model, frame):
        rows_seen["test"] = set(frame.index)
        return predict(model, frame)

    monkeypatch.setattr(LGBMClassifier, "fit", record_fit)
    monkeypatch.setattr(LGBMClassifier, "predict_proba", record_predict)
    app = AppTest.from_file(str(ENTRY), default_timeout=60).run()
    app.checkbox[0].check().run()
    rows = ("0,A,1,low\n1,A,8,high\n0,B,2,low\n1,B,9,high\n" * 160).encode()
    app.file_uploader[0].upload("features.csv", b"outcome,gender,measurement,category\n" + rows).run()
    features = next(field for field in app.multiselect if field.label == "Demo model features")
    assert features.options == ["measurement", "category"]
    features.set_value(["measurement", "category"]).run()
    app.checkbox[1].check().run()
    button = next(item for item in app.button if item.label == "Train demo model and audit")
    button.click().run()
    assert not app.exception and not app.error
    findings, pdf, local, html = app.session_state["uploaded_audit_result"][2]
    assert local and findings.dataset.score_available
    assert len(rows_seen["train"]) == 480 and len(rows_seen["test"]) == findings.dataset.row_count == 160
    assert rows_seen["train"].isdisjoint(rows_seen["test"])
    label = "Demo model trained on this upload."
    assert any(label in item.value for item in app.info)
    assert label in PdfReader(BytesIO(pdf)).pages[0].extract_text()
    assert label in html


def test_demo_uses_the_bundled_sample_and_renders_a_pdf(offline_audit):
    app = AppTest.from_string("from app.app import show_demo\nshow_demo()", default_timeout=60).run()
    assert app.header[0].value == "Demo"
    app.button[0].click().run()
    assert not app.exception
    assert app.download_button[0].label == "Download draft PDF (A4)"
    findings, pdf, local, _ = app.session_state["demo_audit_result"]
    assert not local
    assert findings.dataset.row_count == 14_998
    assert pdf.startswith(b"%PDF-")


@pytest.mark.parametrize("upload", [False, True], ids=["bundled", "upload"])
def test_local_only_deployment_audits_without_a_model_provider(monkeypatch, upload):
    monkeypatch.setenv("HEALTHEQUITY_LOCAL_ONLY", "1")
    monkeypatch.setattr(web, "OpenAIProvider", Mock(side_effect=AssertionError("Unexpected model provider")))
    if upload:
        app = AppTest.from_file(str(ENTRY), default_timeout=60).run()
        app.checkbox[0].check().run()
        rows = ("0,0,A\n1,1,A\n0,1,B\n1,0,B\n" * 30).encode()
        app.file_uploader[0].upload("audit.csv", b"outcome,prediction,gender\n" + rows).run()
    else:
        app = AppTest.from_string("from app.app import show_demo\nshow_demo()", default_timeout=60).run()

    assert all(item.label != "Run locally without OpenAI" for item in app.checkbox)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.download_button[0].label == "Download draft PDF (A4)"
    assert any("Local statistical audit" in item.value for item in app.info)
    web.OpenAIProvider.assert_not_called()


@pytest.mark.parametrize(("failure", "expected_reason"), [
    ("setup", "requires the socksio package"),
    ("connection", "network connection to OpenAI"),
    ("timeout", "exceeded the 60-second timeout"),
])
def test_connection_failure_still_produces_labeled_results_and_pdf(monkeypatch, failure, expected_reason):
    class UnreachableProvider:
        model_name = "test-model"

        def generate(self, **kwargs):
            error_type = APITimeoutError if failure == "timeout" else APIConnectionError
            raise error_type(request=Mock(headers={}))

    def create_provider(config):
        if failure == "setup":
            raise ImportError("Using SOCKS proxy, but the 'socksio' package is not installed.")
        return UnreachableProvider()

    monkeypatch.setattr(web, "load_llm_config", lambda: LLMConfig(model_name="test-model"))
    monkeypatch.setattr(web, "OpenAIProvider", create_provider)
    app = AppTest.from_string("from app.app import show_demo\nshow_demo()", default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert any(expected_reason in item.value for item in app.markdown)
    assert "Local statistical audit" in app.info[0].value
    assert app.download_button[0].label == "Download draft PDF (A4)"
    findings, pdf, local, html = app.session_state["demo_audit_result"]
    assert local
    assert findings.dataset.row_count == 14_998
    assert len(findings.attributes) == 4
    assert all(gap.confidence_interval for gap in findings.attributes[0].fairness_findings)
    assert "Local statistical audit" in PdfReader(BytesIO(pdf)).pages[0].extract_text()
    assert "Local statistical audit" in html


def test_tracking_records_one_aggregate_upload_on_rerun(monkeypatch, tmp_path, offline_audit):
    records = []
    Image.new("RGBA", (84, 48), "#176177").save(tmp_path / "mark.png")
    branding_path = tmp_path / "report.yaml"
    branding_path.write_text("organization_name: Cedar Community Health\nlogo: mark.png\n", encoding="utf-8")
    monkeypatch.setenv("HEALTHEQUITY_REPORT_BRANDING", str(branding_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///test.db")
    monkeypatch.setattr(web.WebAuditRun, "log", lambda record, uri: records.append(record))
    app = AppTest.from_file(str(ENTRY), default_timeout=60).run()
    app.checkbox[0].check().run()
    rows = ("0,0,A\n1,1,A\n0,1,B\n1,0,B\n" * 30 + "1,1,ExcludedCategory\n").encode()
    app.file_uploader[0].upload("audit.csv", b"outcome,prediction,gender\n" + rows).run()
    app.button[0].click().run()
    app.run()

    assert not app.exception and not app.error
    record, = records
    assert record.source == "upload" and record.mode == "agent"
    assert record.mapping.groups == ["gender"]
    assert record.fingerprint.row_count == 121
    aggregate = record._aggregate()
    attribute, = aggregate["attributes"]
    assert attribute["suppressed_group_count"] == 1
    assert "suppressed_groups" not in attribute
    assert len(attribute["statistical_tests"]) == 4
    assert len(attribute["fairness_findings"]) == 3
    trace = record._trace(record._metrics())
    assert trace["metrics"]["validator_passed"] == 1
    assert trace["agent"]["turns"]
    assert all(set(event) == {"name", "latency_ms", "failed"} for event in trace["tools"])
    assert "ExcludedCategory" not in repr((trace, aggregate))
    _, browser_pdf, _, html = app.session_state["uploaded_audit_result"][2]
    assert 'alt="Cedar Community Health logo"' in html
    visible_pages = PdfReader(BytesIO(browser_pdf)).pages
    archived_pages = PdfReader(BytesIO(record.pdf)).pages
    for pages in (visible_pages, archived_pages):
        assert "Cedar Community Health" in pages[0].extract_text() and pages[0].images
    assert any("ExcludedCategory" in page.extract_text() for page in visible_pages)
    assert all("ExcludedCategory" not in page.extract_text() for page in archived_pages)


def test_tracking_records_a_failed_local_tool(monkeypatch):
    records = []
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///test.db")
    monkeypatch.setenv("HEALTHEQUITY_LOCAL_ONLY", "1")
    monkeypatch.setattr(web.WebAuditRun, "log", lambda record, uri: records.append(record))

    def fail_tool(self, request):
        raise ToolExecutionError("Internal tool failure")

    monkeypatch.setattr(AuditToolSession, "_tool_compute_fairness_metrics", fail_tool)
    app = AppTest.from_string("from app.app import show_demo\nshow_demo()").run()
    app.button[0].click().run()
    assert not app.exception and app.error
    record, = records
    assert record.source == "demo" and record.findings is None
    assert record._metrics()["tool_failures"] == 1
    assert record.tools[0]["name"] == "compute_fairness_metrics"
    assert "Internal tool failure" not in repr(record.tools)
