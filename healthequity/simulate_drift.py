"""Build six reproducible monitoring batches from the Diabetes test split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import Booster

from app.drift import (
    AMBER_GAP_CHANGE,
    PSI_THRESHOLD,
    RED_GAP_CHANGE,
    compare_distributions,
    drift_status,
)
from fairness.metrics import compute_fairness_gaps, compute_group_metrics
from fairness.policy import filter_reportable_groups, load_suppression_policy
from healthequity.cli import _write_json

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/samples/diabetes_audit_sample.csv"
DEFAULT_OUTPUT = SAMPLE.with_name("diabetes_drift_history.json")
GROUPS = ("race", "gender", "age", "payer_code")
GROUP_RATES = ("base_rate", "selection_rate", "tpr", "fpr", "ppv")
HEADLINE = ("demographic_parity_difference", "equalized_odds_difference", "ppv_difference")
OLDER_AGES = ("[70-80)", "[80-90)", "[90-100)")
TARGET_RACE = "AfricanAmerican"
SEED = 46
# Younger-row retention and target absolute TPR decrease in each simulated month.
INJECTIONS = ((1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.85, 0.10), (0.45, 0.26), (0.28, 0.34))


def load_test_data(test_path, baseline_dir, sample_path, metadata):
    """Reproduce the fixed baseline predictions before joining features to the demo."""
    config = json.loads((baseline_dir / "config.json").read_text(encoding="utf-8"))
    model = Booster(model_file=str(baseline_dir / "model.txt"))
    if model.feature_name() != config["feature_columns"]:
        raise ValueError("Baseline model and preprocessing schema disagree on the inputs.")
    if config["decision_threshold"] != metadata["decision_threshold"]:
        raise ValueError("Baseline threshold differs from the published audit sample.")

    raw = pd.read_csv(test_path, keep_default_na=False, na_values=[""], low_memory=False,
                      dtype=dict.fromkeys(("diag_1", "diag_2", "diag_3"), "string"))
    sample = pd.read_csv(sample_path, keep_default_na=False, na_values=[""])
    if not raw["encounter_id"].is_unique or len(raw) != metadata["row_count"]:
        raise ValueError("The test split must contain the published number of unique encounters.")
    predictors = raw[config["feature_columns"]].copy()
    for column in config["categorical_features"]:
        categories = config["categories"][column]
        values = predictors[column]
        predictors[column] = pd.Categorical(values.where(values.isin(categories)), categories=categories)
    scores = model.predict(predictors, num_threads=1)
    predictions = scores >= config["decision_threshold"]
    same_groups = raw[list(GROUPS)].astype("string").equals(sample[list(GROUPS)].astype("string"))
    if not (
        same_groups and np.array_equal(raw["target"], sample["outcome"])
        and np.array_equal(predictions, sample["prediction"])
        and np.allclose(scores, sample["score"], rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("The test rows and baseline scores must reproduce the published audit sample in order.")

    gains = zip(model.feature_name(), model.feature_importance(importance_type="gain"), strict=True)
    top_features = sorted(gains, key=lambda pair: -pair[1])[:10]
    features = {
        column: "numeric" if column in config["numeric_features"] else "categorical"
        for column, _ in top_features
    }
    # Use raw predictor values so new categories are counted as distribution changes.
    extra_columns = [column for column in features if column not in sample]
    return sample.join(raw[extra_columns]), features


def split_batches(frame, rng):
    """Keep encounters disjoint and balance group counts within outcome/prediction strata."""
    batch_count = len(INJECTIONS)
    if len(frame) < batch_count:
        raise ValueError("At least six encounters are needed.")
    allocations = [[] for _ in range(batch_count)]
    for positions in frame.groupby(["outcome", "prediction"]).indices.values():
        stratum = frame.iloc[positions]
        # Each demographic column gets its own category codes.
        codes = []
        category_count = 0
        for column in GROUPS:
            labels, categories = pd.factorize(stratum[column], use_na_sentinel=False)
            codes.append(labels + category_count)
            category_count += len(categories)
        codes = np.column_stack(codes)
        weights = 1 / np.sqrt(np.bincount(codes.ravel(), minlength=category_count))
        shuffled = rng.permutation(len(positions))
        rarity = weights[codes].sum(axis=1)
        order = shuffled[np.argsort(-rarity[shuffled], kind="stable")]

        quota, extra = divmod(len(positions), batch_count)
        capacity = np.full(batch_count, quota)
        smallest = sorted(range(batch_count), key=lambda batch: len(allocations[batch]))
        capacity[smallest[:extra]] += 1
        group_counts = np.zeros((batch_count, category_count), dtype=int)
        for row in order:
            row_codes = codes[row]
            cost = (group_counts[:, row_codes] * weights[row_codes]).sum(axis=1)
            cost[capacity == 0] = np.inf
            batch = rng.choice(np.flatnonzero(cost == cost.min()))
            allocations[batch].append(positions[row])
            group_counts[batch, row_codes] += 1
            capacity[batch] -= 1
    return [frame.iloc[sorted(positions)].copy() for positions in allocations]


def inject_drift(batch, retention, tpr_decrease, threshold, rng):
    """Thin younger age bands and reclassify selected true positives as false negatives."""
    if retention != 1:
        older = batch["age"].isin(OLDER_AGES)
        keep = [batch.index[older]]
        for _, younger in batch.loc[~older].groupby("age", dropna=False):
            ordered = younger.iloc[rng.permutation(len(younger))]
            ordered = ordered.sort_values(["race", "outcome", "prediction"], kind="stable")
            retained = round(len(ordered) * retention)
            if retained:
                positions = ((np.arange(retained) + rng.random()) * len(ordered) / retained).astype(int)
                keep.append(ordered.index[positions])
        batch = batch.loc[np.sort(np.concatenate(keep))].copy()

    positives = batch.loc[batch["race"].eq(TARGET_RACE) & batch["outcome"].eq(1)]
    true_positives = positives.loc[positives["prediction"].eq(1)]
    requested = round(len(positives) * tpr_decrease)
    flipped = true_positives.nsmallest(requested, "score").index
    batch.loc[flipped, "score"] = np.nextafter(threshold, 0.0)
    batch.loc[flipped, "prediction"] = 0
    return batch, len(flipped)


def _headline_gaps(metrics):
    if len(metrics) < 2:
        return dict.fromkeys(HEADLINE)
    gaps = compute_fairness_gaps(metrics)["gaps"]
    return {metric: _nullable(gaps.loc[metric, "value"]) for metric in HEADLINE}


def _nullable(value):
    return None if pd.isna(value) else float(value)


def build_history(frame, feature_kinds, threshold, *, model_run_id, seed=SEED):
    """Return the simulated history as aggregates ready for a monitoring view."""
    rng = np.random.default_rng(seed)
    policy = load_suppression_policy()
    reference = None
    previous = {}
    history = []
    for number, (original, (retention, tpr_decrease)) in enumerate(
        zip(split_batches(frame, rng), INJECTIONS, strict=True), start=1
    ):
        batch, flips = inject_drift(original, retention, tpr_decrease, threshold, rng)
        if reference is None:
            reference = batch
        distributions = compare_distributions(reference, batch, feature_kinds=feature_kinds)
        psi_values = [distributions["score"], *distributions["features"].values()]
        max_psi = max((value for value in psi_values if value is not None), default=None)
        attributes = {}
        changes = []
        for attribute in GROUPS:
            reportable, eligibility = filter_reportable_groups(batch, attribute, policy)
            metrics = compute_group_metrics(reportable, attribute) if len(reportable) else pd.DataFrame()
            groups = [{
                "group_value": group,
                "count": int(row["count"]),
                **{key: _nullable(row[key]) for key in GROUP_RATES},
            } for group, row in metrics.iterrows()]
            attributes[attribute] = {
                "groups": groups,
                "suppressed_group_count": int((~eligibility["reportable"]).sum()),
                "headline_gaps": _headline_gaps(metrics),
            }
            if attribute in previous:
                common = previous[attribute].index.intersection(metrics.index, sort=False)
                earlier = _headline_gaps(previous[attribute].loc[common])
                current = _headline_gaps(metrics.loc[common])
                for metric in HEADLINE:
                    if earlier[metric] is not None and current[metric] is not None:
                        changes.append({
                            "attribute": attribute, "metric": metric, "common_group_count": len(common),
                            "previous": earlier[metric], "current": current[metric],
                            "absolute_change": abs(current[metric] - earlier[metric]),
                        })
            previous[attribute] = metrics
        max_gap_change = max((row["absolute_change"] for row in changes), default=None)
        history.append({
            "id": f"month_{number:02d}",
            "status": drift_status(max_gap_change, max_psi),
            "row_count": len(batch),
            "original_row_count": len(original),
            "age_70_plus_share": float(batch["age"].isin(OLDER_AGES).mean()),
            "injection": {
                "younger_retention": retention,
                "targeted_tpr_decrease": tpr_decrease,
                "true_positives_flipped": flips,
            },
            "psi": distributions,
            "max_psi": max_psi,
            "fairness": attributes,
            "headline_gap_changes": changes,
            "max_gap_change": max_gap_change,
        })
    return {
        "schema_version": 1,
        "simulated": True,
        "seed": seed,
        "source_model_run_id": model_run_id,
        "decision_threshold": threshold,
        "reference_batch_id": history[0]["id"],
        "target_race": TARGET_RACE,
        "monitored_features": [{"name": name, "kind": kind} for name, kind in feature_kinds.items()],
        "thresholds": {
            "amber_gap_change": AMBER_GAP_CHANGE, "red_gap_change": RED_GAP_CHANGE, "red_psi": PSI_THRESHOLD,
        },
        "batches": history,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-data", type=Path, default=ROOT / "data/splits/test.csv")
    parser.add_argument("--baseline-dir", type=Path, help="Directory with the saved model.txt and config.json.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    metadata_file = SAMPLE.with_name(f"{SAMPLE.stem}_metadata.json")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    model_run_id = metadata["model_run_id"]
    baseline_dir = args.baseline_dir or ROOT / "mlartifacts" / model_run_id / "artifacts/baseline"
    frame, features = load_test_data(args.test_data, baseline_dir, SAMPLE, metadata)
    history = build_history(frame, features, metadata["decision_threshold"], model_run_id=model_run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, history)
    for batch in history["batches"]:
        print(f"{batch['id']}: {batch['status']}, {batch['row_count']:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
