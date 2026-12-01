from types import SimpleNamespace
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from app import monitoring
from app.audit_tracking import agent_retry_metrics

ENTRY = "from app.monitoring import show_monitoring\nshow_monitoring()"


def test_simulation_is_available_without_exposing_the_tracking_store(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///test.db")
    monkeypatch.delenv("HEALTHEQUITY_SHOW_MLFLOW_MONITORING", raising=False)
    load_runs = Mock(side_effect=AssertionError("Public monitoring must not read MLflow"))
    monkeypatch.setattr(monitoring, "load_tracking_runs", load_runs)
    app = AppTest.from_string(ENTRY, default_timeout=40).run()
    assert not app.exception and not app.warning
    assert not app.radio
    assert app.dataframe[0].value["Alert"].tolist() == [
        "🟢 Green", "🟢 Green", "🟢 Green", "🟠 Amber", "🔴 Red", "🔴 Red",
    ]
    assert app.multiselect[0].value == ["Prediction score", "age"]
    app.selectbox[0].set_value("age").run()
    app.selectbox[1].set_value("PPV").run()
    assert not app.exception
    assert app.dataframe[1].value["Group"].str.startswith("[").all()
    assert "PPV (%)" in app.dataframe[1].value
    load_runs.assert_not_called()


def _run(run_id, metrics, tags, *, status="FINISHED"):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, start_time=1796040000000, status=status),
        data=SimpleNamespace(metrics=metrics, tags=tags),
    )


def test_operations_uses_recorded_verdicts_and_separates_evaluation_modes(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///test.db")
    monkeypatch.setenv("HEALTHEQUITY_SHOW_MLFLOW_MONITORING", "1")
    audits = [
        _run("failed", {"tool_failures": 1, "tool_retries": 0}, {"audit.mode": "statistical"}, status="FAILED"),
        _run("valid", {"tool_failures": 0, "tool_retries": 2, "agent_schema_valid": 1,
                       "agent_validator_passed": 1}, {"audit.mode": "agent"}),
        _run("invalid", {"tool_failures": 0, "agent_schema_valid": 0, "agent_validator_passed": 0}, {}),
    ]
    evaluations = [
        _run("offline", {"schema_validity_rate": 1}, {"evaluation.mode": "offline"}),
        _run("live", {"schema_validity_rate": 0.5}, {"evaluation.mode": "live"}),
    ]
    monkeypatch.setattr(monitoring, "load_tracking_runs", lambda uri: (audits, evaluations))
    app = AppTest.from_string(ENTRY, default_timeout=40).run()
    app.radio[0].set_value("Audit operations").run()

    assert not app.exception
    assert {value.label: value.value for value in app.metric} == {
        "Tool failures": "1", "Tool retries": "2",
        "Agent schema validity": "50.0%", "Agent validator pass rate": "50.0%",
    }
    assert app.dataframe[0].value.iloc[0]["Status"] == "FAILED"
    assert app.dataframe[1].value["Suite run"].tolist() == ["live"]
    app.selectbox[0].set_value("offline").run()
    assert app.dataframe[1].value["Suite run"].tolist() == ["offline"]


def test_agent_retry_counts_and_schema_checks_are_observed():
    error = "AuditFindings schema validation failed."
    claim_failure = "Final findings failed claim validation."
    tool = "compute_fairness_metrics"

    def turn(message=None, *, response=True, structured=True, attempts=()):
        return SimpleNamespace(
            error=message, response=object() if response else None,
            structured_response_requested=structured,
            tool_executions=[SimpleNamespace(call=SimpleNamespace(name=name),
                                             result=SimpleNamespace(is_error=failed))
                             for name, failed in attempts],
        )

    trace = SimpleNamespace(turns=[
        turn(structured=False, attempts=((tool, True), ("profile_dataset", False), (tool, False))),
        turn(error), turn(claim_failure), turn(),
    ])
    assert agent_retry_metrics(trace) == {
        "tool_retries": 1, "schema_retries": 1, "claim_rewrites": 1, "agent_schema_valid": 1,
    }
    assert agent_retry_metrics(SimpleNamespace(turns=[turn(error)]))["agent_schema_valid"] == 0
    failed_transport = agent_retry_metrics(SimpleNamespace(turns=[turn("Model turn failed", response=False)]))
    assert "agent_schema_valid" not in failed_transport


def test_mlflow_failure_preserves_access_to_simulation(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///test.db")
    monkeypatch.setenv("HEALTHEQUITY_SHOW_MLFLOW_MONITORING", "1")
    monkeypatch.setattr(monitoring, "load_tracking_runs", Mock(side_effect=OSError("connection secret")))
    app = AppTest.from_string(ENTRY, default_timeout=40).run()
    app.radio[0].set_value("Audit operations").run()
    assert not app.exception
    assert app.warning[0].value == "MLflow monitoring is unavailable. Check the tracking connection and try again."
    app.radio[0].set_value("Diabetes simulation").run()
    assert len(app.dataframe[0].value) == 6
