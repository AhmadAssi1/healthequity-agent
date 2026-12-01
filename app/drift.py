"""Population Stability Index and monitoring alert rules."""

import numpy as np
import pandas as pd

PSI_THRESHOLD = 0.20
AMBER_GAP_CHANGE = 0.05
RED_GAP_CHANGE = 0.10
PSI_BINS = 10
PSI_MIN_CATEGORY_SHARE = 0.01
PSI_SMOOTHING = 0.0001


def _numeric_counts(reference, current):
    expected = reference.dropna().to_numpy(dtype=float)
    observed = current.dropna().to_numpy(dtype=float)
    if not np.isfinite(expected).all() or not np.isfinite(observed).all():
        raise ValueError("Numeric PSI requires finite observations or missing values.")
    missing = [len(reference) - len(expected), len(current) - len(observed)]
    if not len(expected):
        return [0, missing[0]], [len(observed), missing[1]]

    minimum, maximum = expected.min(), expected.max()
    if minimum == maximum:
        # Keep shifts in either direction visible when the reference is constant.
        return [0, len(expected), 0, missing[0]], [
            np.count_nonzero(observed < minimum),
            np.count_nonzero(observed == minimum),
            np.count_nonzero(observed > minimum),
            missing[1],
        ]

    quantiles = np.arange(1, PSI_BINS) / PSI_BINS
    cuts = np.quantile(expected, quantiles)
    # A repeated minimum often represents a meaningful mass, such as zero visits.
    cuts[cuts == minimum] = np.nextafter(minimum, maximum)
    edges = np.r_[-np.inf, np.unique(cuts), np.inf]
    return (
        [*np.histogram(expected, bins=edges)[0], missing[0]],
        [*np.histogram(observed, bins=edges)[0], missing[1]],
    )


def _categorical_counts(reference, current):
    expected = reference.value_counts(dropna=True)
    observed = current.value_counts(dropna=True)
    categories = expected.index[expected / len(reference) >= PSI_MIN_CATEGORY_SHARE]
    expected_counts = expected.reindex(categories)
    observed_counts = observed.reindex(categories, fill_value=0)
    return (
        [*expected_counts, expected.sum() - expected_counts.sum(), reference.isna().sum()],
        [*observed_counts, observed.sum() - observed_counts.sum(), current.isna().sum()],
    )


def population_stability_index(reference: pd.Series, current: pd.Series, *, categorical=False) -> float:
    """Measure a distribution shift with fixed reference buckets and a missing-value bucket."""
    if reference.empty or current.empty:
        raise ValueError("PSI requires a non-empty reference and current batch.")
    bucket_counts = _categorical_counts if categorical else _numeric_counts
    expected, observed = bucket_counts(reference, current)
    expected = np.maximum(np.asarray(expected) / len(reference), PSI_SMOOTHING)
    observed = np.maximum(np.asarray(observed) / len(current), PSI_SMOOTHING)
    expected /= expected.sum()
    observed /= observed.sum()
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def compare_distributions(reference: pd.DataFrame, current: pd.DataFrame, *, feature_kinds: dict[str, str]):
    """Compare the score and available model features against the same reference."""
    distributions = {"score": "numeric", **feature_kinds}
    psi = {
        column: population_stability_index(reference[column], current[column], categorical=kind == "categorical")
        if column in reference and column in current else None
        for column, kind in distributions.items()
    }
    return {"score": psi.pop("score"), "features": psi}


def drift_status(max_gap_change: float | None, max_psi: float | None) -> str:
    """Apply the monitoring thresholds to the available comparisons."""
    if (max_gap_change is not None and max_gap_change >= RED_GAP_CHANGE) or (
        max_psi is not None and max_psi > PSI_THRESHOLD
    ):
        return "red"
    if max_gap_change is not None and max_gap_change >= AMBER_GAP_CHANGE:
        return "amber"
    return "green" if max_gap_change is not None or max_psi is not None else "unavailable"
