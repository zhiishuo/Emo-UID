# Emo-UID

Reference implementation of **Emotion Unity in Diversity (Emo-UID)** for
multimodal sentiment analysis.

- [`emouid/`](emouid/): model, training objective, and dataset presets. See the
  [architecture map](ARCHITECTURE.md) for equations and tensor shapes.
- [`independent_baselines/`](independent_baselines/): MISR and TriagedMSA models,
  training runner, and example configurations.
- [`discrepancy_evaluation/`](discrepancy_evaluation/): tools for building fixed
  discrepancy groups and evaluating predictions, with aggregate CSVs documented
  in the [data notes](discrepancy_evaluation/DATA_NOTES.md).

## Installation

```bash
python -m pip install -e .
```

The English benchmarks instantiate BERT-base-uncased inside the model and
therefore require the optional language-model dependency:

```bash
python -m pip install -e '.[bert]'
```

## Dataset feature presets

`dataset_config` supplies the feature dimensions for each benchmark:

| Dataset | Language path | Acoustic | Vision | Ordered anchors |
|---|---|---:|---:|---|
| CMU-MOSI | fine-tuned BERT (768) | 5 | 20 | -3 to 3 |
| CMU-MOSEI | fine-tuned BERT (768) | 74 | 35 | -3 to 3 |
| CH-SIMS | provided features (768) | 33 | 709 | -1 to 1 |
| CH-SIMS v2.0 | provided features (768) | 25 | 177 | -1 to 1 |

See [tensor conventions](ARCHITECTURE.md#tensor-conventions) for input shapes.

## Training presets

Each dataset preset also exposes the optimization protocol through
`dataset_config(dataset).training`:

| Dataset | Batch | Max epochs | Early-stop patience | Weight decay |
|---|---:|---:|---:|---:|
| CMU-MOSI | 16 | 60 | 10 | 0.005 |
| CMU-MOSEI | 64 | 45 | 8 | 0.001 |
| CH-SIMS | 4 | 30 | 6 | 0.001 |
| CH-SIMS v2.0 | 4 | 30 | 6 | 0.001 |

All presets use Adam with learning rate `1e-4`, gradient clipping at `0.6`,
and a factor-`0.5` learning-rate reduction after five epochs without validation
improvement. Checkpoints are selected by validation weighted F1. The model
presets expose `K=2`, `theta=0.9`, `tau_o=0.2`, `lambda_CPS=1`, and grouped
objective weights `lambda_f=lambda_p=lambda_d=1`.

## CPU tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
```
