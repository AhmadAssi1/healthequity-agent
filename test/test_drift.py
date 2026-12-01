import json
from math import log

import numpy as np
import pandas as pd
import pytest

from app.drift import (
    PSI_SMOOTHING,
    compare_distributions,
    drift_status,
    population_stability_index,
)
from healthequity.simulate_drift import (
    DEFAULT_OUTPUT,
    GROUPS,
    TARGET_RACE,
    inject_drift,
    split_batches,
)


def test_categorical_psi_matches_the_two_bucket_formula():
    reference = pd.Series(["A", "A", "B", "B"])
    current = pd.Series(["A", "A", "A", "B"])
    # Two empty buckets (other and missing) receive the smoothing floor.
    assert population_stability_index(reference, current, categorical=True) == pytest.approx(
        0.25 * log(3) / (1 + 2 * PSI_SMOOTHING)
    )


def test_numeric_psi_detects_shifts_from_constant_and_missing_references():
    ref = pd.Series([0.0, 0.0, 0.0, np.nan])
    assert population_stability_index(ref, ref.sample(frac=1, random_state=42)) == 0
    assert population_stability_index(ref, pd.Series([1.0, 1.0, 1.0, np.nan])) > 0.20
    assert population_stability_index(pd.Series([np.nan] * 4), ref) > 0.20


def test_categorical_psi_distinguishes_missing_from_a_literal_category():
    reference = pd.Series(["Missing", "Missing", None, None])
    assert population_stability_index(reference, pd.Series([None] * 4), categorical=True) > 0.20
    assert population_stability_index(reference, pd.Series(["new"] * 4), categorical=True) > 0.20


def test_comparison_keeps_absent_columns_unavailable():
    reference = pd.DataFrame({"score": [0.1, 0.2], "age": ["A", "B"]})
    current = pd.DataFrame({"age": ["A", "B"]})
    assert compare_distributions(reference, current, feature_kinds={"age": "categorical", "visits": "numeric"}) == {
        "score": None, "features": {"age": 0.0, "visits": None},
    }


@pytest.mark.parametrize(("change", "psi", "expected"), [
    (0.049, 0.20, "green"),
    (0.05, 0.20, "amber"),
    (0.10, 0.20, "red"),
    (None, 0.201, "red"),
    (None, None, "unavailable"),
])
def test_monitoring_threshold_boundaries(change, psi, expected):
    assert drift_status(change, psi) == expected


def test_simulation_partitions_each_encounter_once_and_balances_label_pairs():
    rows = pd.DataFrame(
        [(i % 2, i // 2 % 2, i % 3, i % 5, i % 7, i % 9) for i in range(101)],
        columns=["outcome", "prediction", *GROUPS],
    )
    batches = split_batches(rows, np.random.default_rng(42))
    indices = [index for batch in batches for index in batch.index]
    assert sorted(indices) == list(rows.index)
    counts = pd.DataFrame([batch.groupby(["outcome", "prediction"]).size() for batch in batches])
    assert ((counts.max() - counts.min()) <= 1).all()
    assert [batch.index.tolist() for batch in batches] == [
        batch.index.tolist() for batch in split_batches(rows, np.random.default_rng(42))
    ]


def test_injection_flips_only_target_true_positives_and_preserves_the_threshold():
    rows = pd.DataFrame({
        "age": ["[70-80)"] * 6,
        "race": [TARGET_RACE] * 4 + ["Other"] * 2,
        "outcome": [1, 1, 1, 0, 1, 0],
        "prediction": [1, 1, 0, 1, 1, 0],
        "score": [0.18, 0.28, 0.1, 0.2, 0.5, 0.1],
    })
    batch, flips = inject_drift(rows.copy(), 1.0, 1 / 3, 0.145, np.random.default_rng(42))
    assert flips == 1
    assert batch.loc[0, "prediction"] == 0
    pd.testing.assert_frame_equal(batch.iloc[1:], rows.iloc[1:])
    np.testing.assert_array_equal(batch["prediction"], batch["score"] >= 0.145)


def test_published_history_has_stable_and_injected_months():
    history = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    batches = history["batches"]
    assert [batch["status"] for batch in batches] == ["green", "green", "green", "amber", "red", "red"]
    assert len(history["monitored_features"]) == 10
    assert sum(batch["original_row_count"] for batch in batches) == 14_998
    assert all(batch["max_psi"] == pytest.approx(max(batch["psi"]["score"], *batch["psi"]["features"].values()))
               for batch in batches)
    assert [batch["injection"]["true_positives_flipped"] for batch in batches[:3]] == [0, 0, 0]
