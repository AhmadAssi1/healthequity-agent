# Diabetes monitoring simulation

The simulation uses 14,998 encounters from the held-out Diabetes test partition.
It splits them into six disjoint encounter batches with synthetic month labels.
The history is a dashboard fixture for the existing LightGBM baseline. Multiple
encounters from a patient may appear in different batches.

```powershell
python -m healthequity.simulate_drift
```

Run the command from the project root. It uses `data/splits/test.csv` and the
saved `baseline/model.txt` and `baseline/config.json` from the model run named
in the bundled sample metadata. Use `--test-data` and `--baseline-dir` to point
to copies elsewhere. The script verifies the test rows in order against the
bundled outcomes, demographic attributes, predictions, and scores before it
builds the simulation. See the [model card](model_card.md) for artifact provenance
and reproduction. The output defaults to
`data/samples/diabetes_drift_history.json` and contains aggregate results.

## Drift injection

The script uses seed 46 and balances the four demographic marginals within
each outcome/prediction stratum. Seed 46 was selected for this demonstration
so the three unmodified batches stay green with the existing thresholds.
The first three months use their original rows and predictions. For later
months, it keeps all ages 70 and older, and retains an evenly spaced sample of
the rows within each younger age band after sorting by race, outcome, and
prediction. The table shows targets before whole-row rounding.

| Simulated month | Younger rows retained | Targeted TPR decrease within AfricanAmerican |
|---|---:|---:|
| 01–03 | 100% | 0 pp |
| 04 | 85% | 10 pp |
| 05 | 45% | 26 pp |
| 06 | 28% | 34 pp |

After age sampling, the script converts up to that fraction of the target
group's positive outcomes from true positives to false negatives, limited by the
available true positives. It chooses the lowest scores among eligible true
positives, sets them just below the original model threshold, and keeps actual
outcomes intact. The history records the number of flips. The resulting rates
describe the simulated batches.

## Monitoring comparisons

PSI always compares a batch to month 01. It covers the positive-class score
and the top ten model features ranked by total LightGBM split gain. Numeric
bucket cuts come from the reference deciles with duplicates removed. A constant
reference value has separate buckets for below, equal to, and above that value.
Categorical reference values below 1% and unseen values share an “other” bucket.
Both approaches track missing values separately. The calculation floors bucket
proportions at 0.0001, renormalizes each distribution, and sums
`(current - reference) * ln(current / reference)` across buckets.

For fairness change alerts, the same reportable groups must be present in both
consecutive batches. The script uses the project's group suppression policy and
recalculates each headline gap on the shared eligible groups. The dashboard can
show the original per-batch gaps and subgroup rates alongside these comparable
changes. A gap change of at least 5 percentage points is amber. A change of at
least 10 points or a PSI above 0.20 is red.
