"""Run a guarded audit and persist aggregate artifacts, including failures."""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from uuid import uuid4

from pydantic import ValidationError

from app.agent import AuditAgent
from app.agent_config import AgentConfig
from app.agent_errors import AgentRunError
from app.data import load_data
from app.llm_config import load_llm_config
from app.openai_provider import OpenAIProvider
from app.report_branding import BrandingError, ReportBranding, load_report_branding
from app.schemas import ColumnMapping
from app.tools import AuditToolSession, ToolBackends
from app.validation import create_dataset_fingerprint, validate_dataset

DEFAULT_GROUPS = ("race", "gender", "age", "payer_code")


@dataclass(frozen=True)
class _BatchSettings:
    agent_config: AgentConfig
    branding: ReportBranding | None


def _write_json(path: Path, payload: dict) -> None:
    """Replace complete JSON atomically; never leave a partially written artifact."""
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(serialized)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--outcome", default="outcome")
    common.add_argument("--prediction", default="prediction")
    common.add_argument("--groups", nargs="+", help="Group columns; defaults to present race/gender/age/payer_code columns.")
    score = common.add_mutually_exclusive_group()
    score.add_argument("--score", help="Risk-score column; detects 'score' when omitted.")
    score.add_argument("--no-score", action="store_true", help="Ignore any risk-score column.")
    common.add_argument("--max-seconds", type=float, default=180.0, help="Agent budget per file, up to 180 seconds.")
    common.add_argument("--branding", type=Path, help="Optional organization branding YAML for reports.")

    parser = argparse.ArgumentParser(prog="python -m healthequity")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", parents=[common], help="Audit a CSV with binary outcomes and predictions.")
    audit.add_argument("file", type=Path)
    audit.add_argument("--output-dir", type=Path, default=Path("outputs/agent_runs"))
    audit.add_argument("--pdf", action="store_true", help="Render a draft PDF after validated audit completion.")
    audit.add_argument("--model-metadata", type=Path, help="Optional model provenance JSON for --pdf.")

    batch = commands.add_parser("batch", parents=[common], help="Audit several CSVs and render a PDF for each success.")
    batch.add_argument("files", type=Path, nargs="+", metavar="CSV")
    batch.add_argument("--output-dir", type=Path, default=Path("outputs/agent_batches"))
    batch.set_defaults(pdf=True)
    return parser


def _audit(args, source: Path, directory: Path, *, batch_settings: _BatchSettings | None = None) -> int:
    started = perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "running", "phase": "input_validation",
        "started_at": datetime.now(UTC).isoformat(), "finished_at": None,
        "elapsed_seconds": None, "trace_id": None, "error": None,
    }
    # Confirm artifact storage works before creating a provider or spending tokens.
    _write_json(directory / "run.json", record)
    print(f"Artifacts: {directory}", flush=True)

    def finish(status, error=None):
        record.update(status=status, error=error, finished_at=datetime.now(UTC).isoformat(),
                      elapsed_seconds=round(perf_counter() - started, 3))
        _write_json(directory / "run.json", record)

    try:
        if source.suffix.lower() != ".csv":
            raise ValueError("This command supports CSV files only.")
        frame = load_data(source)
        groups = args.groups if args.groups is not None else [g for g in DEFAULT_GROUPS if g in frame.columns]
        if not groups:
            raise ValueError("No default group columns found; supply --groups COLUMN [COLUMN ...].")
        score = None if args.no_score else args.score or ("score" if "score" in frame.columns else None)
        mapping = ColumnMapping(outcome=args.outcome, prediction=args.prediction, groups=groups, score=score)
        validate_dataset(frame, mapping)
        config = batch_settings.agent_config if batch_settings else AgentConfig(max_duration_seconds=args.max_seconds)
        model_metadata = None
        if getattr(args, "model_metadata", None) is not None:
            if not getattr(args, "pdf", False):
                raise ValueError("--model-metadata requires --pdf.")
            model_metadata = json.loads(args.model_metadata.read_text(encoding="utf-8"))
            if not isinstance(model_metadata, dict) or model_metadata.get("row_count") != len(frame):
                raise ValueError("Model provenance row count must match the input.")
            from app.management_reporting import validate_report_metadata
            validate_report_metadata(model_metadata, len(frame), mapping.groups)
        branding_path = getattr(args, "branding", None)
        if branding_path is not None and not getattr(args, "pdf", False):
            raise BrandingError("--branding requires --pdf.")
        backends = None
        if getattr(args, "pdf", False):
            import reportlab  # noqa: F401

            from app.reporting import render_report
            branding = batch_settings.branding if batch_settings else load_report_branding(branding_path)
            backends = ToolBackends(render_report=lambda findings: render_report(
                findings, session.get_evidence(), directory / "audit.pdf",
                run_id=directory.name, trace_id=record["trace_id"], model_metadata=model_metadata,
                branding=branding,
            ))
        session = AuditToolSession(frame, mapping, backends=backends)
        record.update(mapping=mapping.model_dump(), fingerprint=create_dataset_fingerprint(frame).model_dump())
    except ValidationError:
        finish("failed", "Invalid column mapping or agent budget; check --help and column names.")
        print(f"Input error: {record['error']}", file=sys.stderr)
        return 2
    except (ValueError, OSError, csv.Error) as error:
        # Validation messages describe schema/columns, not rows. Do not expose
        # parser exceptions, which can include fragments of a patient record.
        message = (str(error) if type(error) in (ValueError, BrandingError)
                   else f"Unable to read CSV ({type(error).__name__}).")
        finish("failed", message)
        print(f"Input error: {message}", file=sys.stderr)
        return 2

    record["phase"] = "provider_setup"
    _write_json(directory / "run.json", record)
    try:
        llm_config = load_llm_config()
        provider = OpenAIProvider(llm_config)
        agent = AuditAgent(provider=provider, session=session, llm_config=llm_config, config=config)
        record.update(phase="audit", llm_config=llm_config.model_dump())
        _write_json(directory / "run.json", record)
        print(f"Dataset rows: {len(frame)}\nRunning live audit...", flush=True)
        result = agent.run()
    except AgentRunError as error:
        record["trace_id"] = error.trace.run_id
        _write_json(directory / "trace.json", error.trace.model_dump(mode="json"))
        if error.trace.claims_validation is not None:
            _write_json(directory / "claims_validation.json", error.trace.claims_validation.model_dump(mode="json"))
        finish("failed", str(error))
        print(f"Status: FAILED\nError: {error}\nTrace: {directory / 'trace.json'}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        finish("interrupted", "Interrupted by the user; a complete agent trace is unavailable.")
        print("Audit interrupted; run.json was saved.", file=sys.stderr)
        return 130
    except OSError:
        raise  # Storage errors must be reported as storage failures.
    except Exception as error:  # noqa: BLE001
        # Provider setup/transport exceptions may contain API credentials.
        finish("failed", f"Provider setup failed ({type(error).__name__}); check OpenAI configuration.")
        print(f"Error: {record['error']}", file=sys.stderr)
        return 2

    record.update(phase="saving", trace_id=result.trace.run_id)
    _write_json(directory / "trace.json", result.trace.model_dump(mode="json"))
    _write_json(directory / "findings.json", result.findings.model_dump(mode="json"))
    if result.claims_validation is not None:
        _write_json(directory / "claims_validation.json", result.claims_validation.model_dump(mode="json"))
    finish("completed")
    if getattr(args, "pdf", False):
        report_started = perf_counter()
        try:
            receipt = session.invoke("render_report", {})
            record.update(report_status="draft", report_pdf=receipt.pdf_path,
                          report_seconds=round(perf_counter() - report_started, 3))
            _write_json(directory / "run.json", record)
            print(f"Draft PDF: {receipt.pdf_path}")
        except Exception as error:  # noqa: BLE001
            record.update(report_status="failed", report_error_type=type(error).__name__)
            _write_json(directory / "run.json", record)
            print(f"Audit completed; PDF rendering failed ({type(error).__name__}). Saved evidence is retained.", file=sys.stderr)
            return 3
    print(f"Status: completed\nElapsed seconds: {record['elapsed_seconds']}")
    print(f"Model turns: {len(result.trace.turns)}")
    print(f"Tool calls: {sum(len(t.tool_executions) for t in result.trace.turns)}")
    print(f"Severity corrections: {len(result.trace.severity_corrections)}")
    print(f"Claims validation: {result.claims_validation.passed if result.claims_validation else None}")
    print("Human review of narrative findings remains required.")
    print(f"Trace: {directory / 'trace.json'}\nFindings: {directory / 'findings.json'}")
    return 0


def _batch(args) -> int:
    try:
        settings = _BatchSettings(AgentConfig(max_duration_seconds=args.max_seconds),
                                  load_report_branding(args.branding))
    except ValidationError:
        print("Batch input error: the per-file agent budget must be positive and at most 180 seconds.", file=sys.stderr)
        return 2
    except BrandingError as error:
        print(f"Batch input error: {error}", file=sys.stderr)
        return 2

    directory = args.output_dir / uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    summary = directory / "batch.json"
    files = [{"source_file": path.name, "status": "pending"} for path in args.files]
    record = {"status": "running", "started_at": datetime.now(UTC).isoformat(), "files": files}
    _write_json(summary, record)
    print(f"Batch summary: {summary}", flush=True)
    interrupted = False
    item = None
    try:
        for index, (source, item) in enumerate(zip(args.files, files, strict=True), start=1):
            run_directory = directory / uuid4().hex
            item.update(status="running", run_directory=run_directory.name)
            _write_json(summary, record)
            print(f"[{index}/{len(files)}] {source.name!r}", flush=True)
            try:
                exit_code = _audit(args, source, run_directory, batch_settings=settings)
            except OSError as error:
                exit_code = 3
                item["error"] = f"Cannot save audit artifacts ({type(error).__name__})."
                print(item["error"], file=sys.stderr)
            except Exception as error:  # noqa: BLE001 - independent files can still run.
                exit_code = 1
                item["error"] = f"Unexpected audit failure ({type(error).__name__})."
                print(item["error"], file=sys.stderr)

            item["exit_code"] = exit_code
            if exit_code == 130:
                item["status"] = "interrupted"
                interrupted = True
                break
            if exit_code == 0:
                item.update(status="completed", pdf=f"{run_directory.name}/audit.pdf")
            else:
                item["status"] = "failed"
            _write_json(summary, record)
    except KeyboardInterrupt:
        interrupted = True
        if item is not None and item["status"] == "running":
            item.update(status="interrupted", exit_code=130)

    counts = {status: sum(item["status"] == status for item in files)
              for status in ("completed", "failed", "interrupted", "pending")}
    if interrupted:
        status, exit_code = "interrupted", 130
    elif counts["failed"]:
        status, exit_code = "completed_with_errors", 1
    else:
        status, exit_code = "completed", 0
    record.update(status=status, finished_at=datetime.now(UTC).isoformat(), counts=counts)
    _write_json(summary, record)
    print(f"Batch {status}: {counts['completed']}/{len(files)} reports ready. Summary: {summary}")
    return exit_code


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "batch":
            return _batch(args)
        return _audit(args, args.file, args.output_dir / uuid4().hex)
    except OSError as error:
        print(f"Cannot save audit artifacts ({type(error).__name__}); check output directory and disk space.", file=sys.stderr)
        return 3
