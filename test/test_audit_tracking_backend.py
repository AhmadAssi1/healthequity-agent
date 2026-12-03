from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.audit_tracking import WebAuditRun
from app.schemas import ColumnMapping, DatasetFingerprint

POSTGRES_URI = "postgresql://audit:test%40password@db.example.invalid/audit?sslmode=verify-full"
ARTIFACT_ROOT = "s3://health-audits/audits"


@pytest.fixture
def audit():
    mapping = ColumnMapping(outcome="outcome", prediction="prediction", groups=["race"])
    fingerprint = DatasetFingerprint(row_count=120, columns_hash="sample")
    return WebAuditRun("demo", fingerprint, mapping, None, pdf=b"%PDF-1.7")


def test_postgres_places_artifacts_in_configured_bucket(audit, monkeypatch):
    monkeypatch.setenv("HEALTHEQUITY_MLFLOW_ARTIFACT_ROOT", ARTIFACT_ROOT)
    client = Mock()
    client.get_experiment_by_name.return_value = None
    client.create_experiment.return_value = "experiment"
    client.create_run.return_value.info.run_id = "run"
    make_client = Mock(return_value=client)
    monkeypatch.setattr("mlflow.MlflowClient", make_client)

    assert audit.log(POSTGRES_URI) == "run"
    make_client.assert_called_once_with(
        tracking_uri="postgresql+psycopg2://audit:test%40password@db.example.invalid/audit?sslmode=verify-full",
    )
    client.create_experiment.assert_called_once_with("audits", artifact_location=ARTIFACT_ROOT)
    assert [call.args[2] for call in client.log_dict.call_args_list] == ["audit.json", "trace.json"]
    client.log_artifact.assert_called_once()


def test_postgres_keeps_an_explicit_driver(audit, monkeypatch):
    monkeypatch.setenv("HEALTHEQUITY_MLFLOW_ARTIFACT_ROOT", ARTIFACT_ROOT)
    client = Mock()
    client.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="experiment", artifact_location=ARTIFACT_ROOT,
    )
    make_client = Mock(return_value=client)
    monkeypatch.setattr("mlflow.MlflowClient", make_client)
    uri = "postgresql+psycopg://audit@db.example.invalid/audit"

    audit.log(uri)
    make_client.assert_called_once_with(tracking_uri=uri)


def test_postgres_requires_remote_artifact_storage_before_connecting(audit, monkeypatch):
    monkeypatch.delenv("HEALTHEQUITY_MLFLOW_ARTIFACT_ROOT", raising=False)
    client = Mock()
    monkeypatch.setattr("mlflow.MlflowClient", client)

    with pytest.raises(ValueError, match="s3:// artifact root"):
        audit.log(POSTGRES_URI)
    client.assert_not_called()


def test_postgres_rejects_existing_experiment_on_a_local_filesystem(audit, monkeypatch):
    monkeypatch.setenv("HEALTHEQUITY_MLFLOW_ARTIFACT_ROOT", ARTIFACT_ROOT)
    client = Mock()
    client.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="experiment", artifact_location="file:///tmp/mlruns/audits",
    )
    monkeypatch.setattr("mlflow.MlflowClient", Mock(return_value=client))

    with pytest.raises(ValueError, match="different artifact root"):
        audit.log(POSTGRES_URI)
    client.create_run.assert_not_called()
