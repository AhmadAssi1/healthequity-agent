"""Streamlit monitoring for the bundled simulation and operator MLflow runs."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from app.audit_tracking import EXPERIMENT as AUDIT_EXPERIMENT
from app.reporting import METRIC_NAMES
from evals.tracking import EXPERIMENT as EVALUATION_EXPERIMENT

SIMULATION = Path(__file__).resolve().parents[1] / "data/samples/diabetes_drift_history.json"
AUDIT_LIMIT = 100
EVALUATION_LIMIT = 50
GROUP_RATES = {
    "TPR": "tpr", "FPR": "fpr", "PPV": "ppv", "Selection rate": "selection_rate",
}
ATTRIBUTES = {"race": "Race", "gender": "Gender", "age": "Age", "payer_code": "Payer code"}
ALERTS = {"green": "🟢 Green", "amber": "🟠 Amber", "red": "🔴 Red", "unavailable": "Unavailable"}
EVALUATION_RATES = {
    "Tool selection": "tool_selection_accuracy",
    "Numeric accuracy": "numeric_accuracy",
    "Schema validity": "schema_validity_rate",
    "Claims validation": "automated_final_claims_pass_rate",
}


def _percent(value):
    return None if value is None else 100 * value


def _month(batch_id):
    return batch_id.replace("month_", "Month ")


def _alert_row(batch, thresholds):
    psi = {"Prediction score": batch["psi"]["score"], **batch["psi"]["features"]}
    gap = max(batch["headline_gap_changes"], key=lambda row: row["absolute_change"], default=None)
    reasons = []
    if batch["max_psi"] is not None and batch["max_psi"] > thresholds["red_psi"]:
        reasons.append(f"PSI · {max((name for name in psi if psi[name] is not None), key=psi.get)}")
    if gap is not None and gap["absolute_change"] >= thresholds["amber_gap_change"]:
        reasons.append(f"{ATTRIBUTES.get(gap['attribute'], gap['attribute'])} · {METRIC_NAMES[gap['metric']]}")
    return {
        "Batch": _month(batch["id"]),
        "Alert": ALERTS[batch["status"]],
        "Rows": batch["row_count"],
        "Largest gap change (pp)": _percent(batch["max_gap_change"]),
        "Highest PSI": batch["max_psi"],
        "Alert drivers": " / ".join(reasons),
    }


def _show_drift(history):
    batches = history["batches"]
    thresholds = history["thresholds"]
    st.caption(
        f"Simulated Diabetes test batches. PSI compares each batch with {_month(history['reference_batch_id'])}. "
        "Fairness gaps are compared with the previous batch on shared eligible groups."
    )
    st.subheader("Drift alerts")
    st.dataframe(
        [_alert_row(batch, thresholds) for batch in batches],
        hide_index=True,
        column_config={
            "Largest gap change (pp)": st.column_config.NumberColumn(format="%.2f"),
            "Highest PSI": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption(
        f"Amber from {_percent(thresholds['amber_gap_change']):g} percentage points of gap change. "
        f"Red from {_percent(thresholds['red_gap_change']):g} points or PSI above {thresholds['red_psi']:.2f}."
    )
    st.subheader("Distribution drift")
    features = ["Prediction score", *[feature["name"] for feature in history["monitored_features"]]]
    selected = st.multiselect("Distributions to compare", features, default=["Prediction score", "age"])
    if selected:
        rows = [{
            "Batch": _month(batch["id"]), "Distribution": name, "PSI": value,
        } for batch in batches
            for name, value in {"Prediction score": batch["psi"]["score"], **batch["psi"]["features"]}.items()
            if name in selected]
        st.line_chart(pd.DataFrame(rows), x="Batch", y="PSI", color="Distribution", height=255)


def _show_subgroups(batches):
    st.subheader("Subgroup performance")
    one, two = st.columns(2)
    attribute = one.selectbox("Group attribute", list(ATTRIBUTES), format_func=ATTRIBUTES.get)
    rate_label = two.selectbox("Rate", list(GROUP_RATES))
    groups = [{
        ("Missing" if group["group_value"] is None else str(group["group_value"])): group
        for group in batch["fairness"][attribute]["groups"]
    } for batch in batches]
    options = sorted({label for batch_groups in groups for label in batch_groups})
    if not options:
        st.info("No groups meet the reporting thresholds for this attribute.")
        return
    selected = st.multiselect("Groups to compare", options, default=options, key=f"monitoring_groups_{attribute}")
    if not selected:
        return
    points = [{
        "Batch": _month(batch["id"]),
        "Group": label,
        f"{rate_label} (%)": _percent(batch_groups.get(label, {}).get(GROUP_RATES[rate_label])),
    } for batch, batch_groups in zip(batches, groups, strict=True) for label in selected]
    st.line_chart(pd.DataFrame(points), x="Batch", y=f"{rate_label} (%)", color="Group", height=280)
    st.caption("Rates are available for groups that meet the reporting thresholds in each batch.")
    with st.expander("Subgroup rates by batch"):
        st.dataframe([{
            "Batch": _month(batch["id"]),
            "Group": label,
            "Rows": group["count"],
            **{f"{name} (%)": _percent(group[key]) for name, key in GROUP_RATES.items()},
        } for batch, batch_groups in zip(batches, groups, strict=True)
            for label, group in batch_groups.items() if label in selected
        ], hide_index=True, column_config={
            f"{name} (%)": st.column_config.NumberColumn(format="%.2f") for name in GROUP_RATES
        })


def _experiment_runs(client, experiment_name, limit, filter_string=""):
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return []
    return client.search_runs(
        [experiment.experiment_id], filter_string=filter_string,
        max_results=limit, order_by=["attributes.start_time DESC"],
    )


def load_tracking_runs(tracking_uri):
    """Read run-level telemetry and suite-level evaluation metrics only."""
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    audits = _experiment_runs(client, AUDIT_EXPERIMENT, AUDIT_LIMIT)
    evaluations = _experiment_runs(
        client, EVALUATION_EXPERIMENT, EVALUATION_LIMIT,
        "tags.`evaluation.source_sha256` LIKE '%'",
    )
    return audits, evaluations


def _run_datetime(run):
    return datetime.fromtimestamp(run.info.start_time / 1000, UTC)


def _recorded_values(runs, metric):
    return [run.data.metrics[metric] for run in runs if metric in run.data.metrics]


def _show_audit_runs(runs):
    st.subheader("Recent audit runs")
    if not runs:
        st.info("No audit runs are recorded in the configured MLflow store.")
        return
    st.caption(f"Latest {len(runs)} runs, up to {AUDIT_LIMIT}. Summaries use recorded telemetry.")
    one, two, three, four = st.columns(4)
    for column, label, metric in (
        (one, "Tool failures", "tool_failures"), (two, "Tool retries", "tool_retries"),
    ):
        values = _recorded_values(runs, metric)
        column.metric(label, str(int(sum(values))) if values else "—", help=f"Recorded for {len(values)} runs.")
    for column, label, metric in (
        (three, "Agent schema validity", "agent_schema_valid"),
        (four, "Agent validator pass rate", "agent_validator_passed"),
    ):
        values = _recorded_values(runs, metric)
        column.metric(
            label, f"{sum(values) / len(values):.1%}" if values else "—",
            help=f"Based on {len(values)} runs with a recorded verdict.",
        )

    st.dataframe(pd.DataFrame([{
        "Started (UTC)": _run_datetime(run).strftime("%Y-%m-%d %H:%M:%S"),
        "Run": run.info.run_id,
        "Source": run.data.tags.get("audit.source"),
        "Mode": run.data.tags.get("audit.mode"),
        "Status": run.info.status,
        "Tool failures": run.data.metrics.get("tool_failures"),
        "Tool retries": run.data.metrics.get("tool_retries"),
        "Schema retries": run.data.metrics.get("schema_retries"),
        "Claim rewrites": run.data.metrics.get("claim_rewrites"),
    } for run in runs]), hide_index=True)


def _show_evaluations(runs):
    st.subheader("Evaluation trend")
    modes = [mode for mode in ("live", "offline") if any(
        run.data.tags.get("evaluation.mode") == mode for run in runs
    )]
    if not modes:
        st.info("No evaluation suites are recorded in this MLflow store.")
        return
    mode = st.selectbox("Evaluation mode", modes, format_func=str.capitalize)
    selected = [run for run in runs if run.data.tags.get("evaluation.mode") == mode]
    rows = [{
        "Started (UTC)": _run_datetime(run),
        "Measure": label,
        "Rate (%)": _percent(run.data.metrics[metric]),
    } for run in selected for label, metric in EVALUATION_RATES.items() if metric in run.data.metrics]
    if rows:
        st.line_chart(
            pd.DataFrame(rows), x="Started (UTC)", y="Rate (%)", color="Measure", height=265,
        )
    st.dataframe(pd.DataFrame([{
        "Started (UTC)": _run_datetime(run).strftime("%Y-%m-%d %H:%M:%S"),
        "Suite run": run.info.run_id,
        **{f"{label} (%)": _percent(run.data.metrics.get(metric)) for label, metric in EVALUATION_RATES.items()},
    } for run in selected]), hide_index=True, column_config={
        f"{label} (%)": st.column_config.NumberColumn(format="%.2f") for label in EVALUATION_RATES
    })


def show_monitoring():
    st.header("Monitoring")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri and os.getenv("HEALTHEQUITY_SHOW_MLFLOW_MONITORING") == "1":
        view = st.radio("Monitoring view", ["Diabetes simulation", "Audit operations"], horizontal=True)
        if view == "Audit operations":
            try:
                audits, evaluations = load_tracking_runs(tracking_uri)
            except Exception:  # noqa: BLE001 - tracking is optional and errors may contain connection details.
                st.warning("MLflow monitoring is unavailable. Check the tracking connection and try again.")
                return
            _show_audit_runs(audits)
            _show_evaluations(evaluations)
            return

    try:
        history = json.loads(SIMULATION.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.warning("The bundled Diabetes simulation could not be loaded.")
        return
    _show_drift(history)
    _show_subgroups(history["batches"])
