# MISR and TriagedMSA baselines

These are independent implementations based on the source papers, rather than
the original authors' official code.

| Baseline | Source | Documentation |
| --- | --- | --- |
| MISR | Zhu et al., *Multimodal Invariant Sentiment Representation Learning*, Findings of ACL 2025, pp. 14743–14755 | [Method map](misr/METHOD_MAP.md) · [Training protocol](misr/FULL_TRAIN_PROTOCOL.md) |
| TriagedMSA | Luo et al., *TriagedMSA: Triaging Sentimental Disagreement in Multimodal Sentiment Analysis*, IEEE TAFFC 16(3), pp. 1557–1569, DOI 10.1109/TAFFC.2024.3524789 | [Method map](triagedmsa/METHOD_MAP.md) · [Training protocol](triagedmsa/FULL_TRAIN_PROTOCOL.md) |

## Setup and CPU tests

From `independent_baselines/`, using Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s misr -p 'test_*.py'
python -m unittest discover -s triagedmsa -p 'test_*.py'
python -m unittest discover -s . -p 'test_training_contract.py'
```

Run the test commands separately. The training contract suite uses a small BERT
initialized locally. For training, use a PyTorch build compatible with your CUDA
driver.

## Data

Only load trusted pickles and checkpoints: deserialization can execute code.

Prepare a pickle (`.pkl` or gzip-compressed `.gz`) with `train`, `valid`, and
`test` dictionaries. Each split contains:

| Key | Format |
| --- | --- |
| `text_bert` | Integer `[N,3,T]`: token IDs, binary attention mask, token-type IDs |
| `audio`, `vision` | Float `[N,T,D]`, aligned to the text positions and finite on valid tokens |
| `regression_labels` | Finite continuous sentiment targets, `[N]` or `[N,1]` |
| `id` or `ids` | Stable IDs, unique within each split and disjoint across splits |

Masks must be nonempty and right-padded. Check that acoustic and visual frames
align to the tokenized text, including special tokens and subwords. Supply
stable IDs for cross-split overlap checks; otherwise IDs are generated from
split names and row indices. Run `python audit_data.py PATH` to check structure
and report the data SHA-256.

Supply a local BERT checkpoint loadable by Transformers `AutoModel` with
`last_hidden_state` output. Set `model_kwargs.language_dim` to its hidden width.
The runner infers audio and vision widths and TriagedMSA's `max_length` from
the training features.

## Training and evaluation

Copy an [example config](configs/) to `configs/<name>.local.json`, set the data
path and SHA-256 and the local BERT path, then remove `_example_only`. Relative
paths resolve from the working directory. The examples use seed 1111.

The runner uses one NVIDIA GPU at logical `cuda:0` and caps the PyTorch
allocator at 40% of device memory.

```bash
python train_full.py --config configs/misr_mosi.local.json --run-dir runs/misr-mosi-seed1111
python train_full.py --config configs/misr_mosi.local.json --run-dir runs/misr-mosi-seed1111 --resume
python train_full.py --config configs/misr_mosi.local.json --run-dir runs/misr-mosi-seed1111 --evaluate-only
```

Training writes `best.pt`, `latest.pt`, validation predictions, and run metadata.
Resume an interrupted run with the same config, code, and data. Deferred
evaluation loads `best.pt` and writes test predictions and metrics. Never
select configurations or checkpoints on the test split.

For a small CUDA check with trusted MOSEI features, see
`python run_real_data_smoke.py --help`.
