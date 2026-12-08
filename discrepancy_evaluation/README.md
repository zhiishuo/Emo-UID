# Discrepancy evaluation

Build fixed groups from sample-level modality scores and compute MAE by group
for one model at a time. The scripts use Python 3.9+ and the standard library.
See [data notes](DATA_NOTES.md) for the accompanying aggregate CSVs.

## Build groups

Supply a UTF-8 CSV with this exact header:

```text
dataset,sample_id,text,audio,visual
```

Use finite modality scores on a common scale and a unique `(dataset,sample_id)`
for each row. IDs are strings, including any leading zeros. Discrepancy is
`max(text, audio, visual) - min(text, audio, visual)`.

Supply a JSON configuration with exactly `source_type`, `source_description`,
and `datasets`. Use `official_labels` or `frozen_reference_predictions`.
Describe the annotation release and scale, or the reference checkpoint,
inference settings, and scale. Example with synthetic data:

```json
{
  "source_type": "official_labels",
  "source_description": "Synthetic example scores",
  "datasets": {
    "synthetic": {"edges": [0, 1, 2, 3, 4], "closure": "left"}
  }
}
```

Dataset names must match the CSV. Each dataset needs strictly increasing,
finite, nonnegative numeric edges. Group IDs are zero-based interval indices.
`left` uses `[lo, hi)` and `right` uses `(lo, hi]` for every interval,
including the outermost ones. Scores and edges use binary64 arithmetic.

From this directory:

```sh
python build_groups.py --input samples.csv --config protocol.json --output groups
```

The output contains `groups.csv` (included rows with discrepancy and group),
`exclusions.csv` (scores outside the configured intervals), a copy of
`config.json`, and a `manifest.json` with counts and SHA-256 hashes. Both
commands require a new output directory under an existing directory.

## Evaluate predictions

Supply a separate prediction CSV for each model or run:

```text
dataset,sample_id,target,prediction
```

Provide a finite task target and prediction for exactly each included ID.
The evaluator checks hashes and group assignments and joins by dataset and
sample ID. Use the same groups and targets across models.

```sh
python evaluate_groups.py --groups-dir groups --predictions predictions.csv --output evaluation
python -m unittest discover -s . -p 'test_*.py'
```

Evaluation writes `metrics.csv` with interval settings, sample counts, and
MAE; empty groups have `n=0` and `mae=NA`. At least one included sample is
required. The evaluation `manifest.json` records SHA-256 hashes.
