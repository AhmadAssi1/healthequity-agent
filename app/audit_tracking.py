"""Publish aggregate web audit records to the configured MLflow store."""

import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

from app.agent_schemas import STRUCTURED_OUTPUT_SCHEMA_ERRORS, AgentRunTrace
from app.audit_schemas import AuditFindings
from app.schemas import ColumnMapping, DatasetFingerprint

EXPERIMENT = "audits"


def _experiment_location(tracking_uri):
    scheme = urlsplit(tracking_uri).scheme.split("+", 1)[0]
    if scheme == "sqlite":
        return (Path("mlartifacts") / EXPERIMENT).resolve().as_uri()
    if scheme == "postgresql":
        location = os.getenv("HEALTHEQUITY_MLFLOW_ARTIFACT_ROOT", "").strip().rstrip("/")
        parsed = urlsplit(location)
        if parsed.scheme != "s3" or not parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError("PostgreSQL tracking requires an s3:// artifact root.")
        return location
    return None


def agent_retry_metrics(trace: AgentRunTrace):
    """Summarize observed checks and retries without storing provider messages."""
    structured = [turn for turn in trace.turns if turn.structured_response_requested]
    schema_checks = [
        int(turn.error not in STRUCTURED_OUTPUT_SCHEMA_ERRORS)
        for turn in structured
        if turn.response is not None
        and (turn.error is None or not turn.error.startswith("Model turn failed"))
    ]
    failed_tools = set()
    tool_retries = 0
    for turn in trace.turns:
        for execution in turn.tool_executions:
            name = execution.call.name
            if name in failed_tools:
                tool_retries += 1
                failed_tools.discard(name)
            if execution.result.is_error:
                failed_tools.add(name)
    metrics = {
        "tool_retries": tool_retries,
        "schema_retries": sum(turn.error in STRUCTURED_OUTPUT_SCHEMA_ERRORS for turn in structured[:-1]),
        "claim_rewrites": sum(turn.error == "Final findings failed claim validation." for turn in structured[:-1]),
    }
    if schema_checks:
        metrics["agent_schema_valid"] = schema_checks[-1]
    return metrics


@dataclass
class WebAuditRun:
    source: str
    fingerprint: DatasetFingerprint
    mapping: ColumnMapping
    model_run_id: str | None
    audit_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started: float = field(default_factory=perf_counter)
    mode: str = "statistical"
    tools: list[dict] = field(default_factory=list)
    agent: AgentRunTrace | None = None
    findings: AuditFindings | None = None
    pdf: bytes | None = None

    def _metrics(self):
        metrics = {
            "audit_seconds": perf_counter() - self.started,
            "row_count": self.fingerprint.row_count,
            "tool_failures": sum(event["failed"] for event in self.tools),
            "tool_calls": len(self.tools),
            "tool_retries": 0,
            "pdf_available": int(self.pdf is not None),
        }
        if self.findings is not None:
            metrics["validator_passed"] = 1
        if self.agent is not None:
            metrics.update(agent_retry_metrics(self.agent))
            if self.agent.finished_at is not None:
                metrics["agent_seconds"] = (self.agent.finished_at - self.agent.started_at).total_seconds()
            usages = [turn.response.usage if turn.response else None for turn in self.agent.turns]
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                values = [getattr(usage, key, None) for usage in usages]
                if values and all(value is not None for value in values):
                    metrics[key] = sum(values)
            validation = self.agent.claims_validation
            grounding = self.agent.summary_grounding
            if grounding is not None and not grounding.validation.passed:
                validation = grounding.validation
            if validation is not None:
                verdict = int(validation.passed)
                metrics["agent_validator_passed"] = verdict
                metrics.setdefault("validator_passed", verdict)
        return metrics

    def _aggregate(self):
        attributes = []
        if self.findings is not None:
            for attribute in self.findings.attributes:
                data = attribute.model_dump(mode="json", exclude={"suppressed_groups"})
                data["suppressed_group_count"] = len(attribute.suppressed_groups)
                attributes.append(data)
        return {
            "schema_version": 1,
            "audit_id": self.audit_id,
            "source": self.source,
            "mode": self.mode,
            "dataset_fingerprint": self.fingerprint.model_dump(mode="json"),
            "column_mapping": self.mapping.model_dump(mode="json"),
            "source_model_run_id": self.model_run_id,
            "attributes": attributes,
        }

    def _trace(self, metrics):
        trace = {"audit_id": self.audit_id, "mode": self.mode, "tools": self.tools, "metrics": metrics}
        if self.agent is not None:
            trace["agent"] = {
                "trace_id": self.agent.run_id,
                "status": self.agent.status,
                "model": self.agent.llm_config.model_name,
                "turns": [{
                    "number": turn.turn_number,
                    "latency_ms": turn.latency_ms,
                    "failed": turn.error is not None,
                    "structured_response_requested": turn.structured_response_requested,
                    "usage": turn.response.usage.model_dump(mode="json") if turn.response else None,
                } for turn in self.agent.turns],
                "validation_attempts": [verdict.passed for verdict in self.agent.claims_validation_attempts],
            }
        return trace

    def log(self, tracking_uri):
        """Write one MLflow run, keeping provider messages and tool payloads in memory."""
        from mlflow import MlflowClient
        from mlflow.entities import Metric
        from mlflow.exceptions import MlflowException

        # Supabase copies a bare PostgreSQL URI. Keep it on the driver shipped
        # with the app even when SQLAlchemy changes its default.
        if tracking_uri.startswith("postgresql://"):
            tracking_uri = tracking_uri.replace("postgresql://", "postgresql+psycopg2://", 1)

        location = _experiment_location(tracking_uri)
        metrics = self._metrics()
        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name(EXPERIMENT)
        if experiment is None:
            try:
                experiment_id = client.create_experiment(EXPERIMENT, artifact_location=location)
            except MlflowException as error:
                if error.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
                experiment = client.get_experiment_by_name(EXPERIMENT)
                if experiment is None:
                    raise
        if experiment is not None:
            if location and location.startswith("s3://") and experiment.artifact_location.rstrip("/") != location:
                raise ValueError("The existing audits experiment uses a different artifact root.")
            experiment_id = experiment.experiment_id
        started_ms = int(self.started_at.timestamp() * 1000)
        tags = {"audit.id": self.audit_id, "audit.source": self.source, "audit.mode": self.mode}
        if self.model_run_id is not None:
            tags["audit.source_model_run_id"] = self.model_run_id
        run = client.create_run(experiment_id, start_time=started_ms, tags=tags,
                                run_name=f"{self.source}-{self.audit_id[:8]}")
        run_id = run.info.run_id
        try:
            client.log_batch(run_id, metrics=[Metric(key, value, started_ms, 0) for key, value in metrics.items()])
            client.log_dict(run_id, self._aggregate(), "audit.json")
            client.log_dict(run_id, self._trace(metrics), "trace.json")
            if self.pdf is not None:
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "audit.pdf"
                    path.write_bytes(self.pdf)
                    client.log_artifact(run_id, str(path))
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id, status="FINISHED" if self.findings is not None else "FAILED")
        return run_id
