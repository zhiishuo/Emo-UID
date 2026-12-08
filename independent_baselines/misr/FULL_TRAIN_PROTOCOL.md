# MISR training protocol

Paper settings: Section 4.2 and Tables 5–6. See the [baseline references](../README.md).
See [example configs](../configs/) and the [JSON settings](FULL_TRAIN_PROTOCOL.json).

| Setting | MOSI | MOSEI |
| --- | --- | --- |
| Text dimensions in Table 6 | 768, 1024 | 768, 1024 |
| Audio / vision widths | 5 / 20 | 74 / 35 |
| Train / validation / test sizes | 1284 / 229 / 686 | 16326 / 1871 / 4659 |
| Optimizer | Adam | Adam |
| Batch size / epoch cap | 32 / 100 | 32 / 100 |
| BERT / core learning rates | 5e-6 / 1e-4 | 5e-6 / 1e-4 |
| Sequence length / FC width | 50 / 128 | 50 / 128 |
| SP / DC / IC coefficients | 1 / 0.4 / 1 | 1 / 0.4 / 1 |
| Task loss / label range | L1 / [-3, 3] | L1 / [-3, 3] |

## Runner choices

- We fine-tune all BERT parameters with a separate learning rate. The examples
  use BERT-base width 768; set `language_dim=1024` for a matching large checkpoint.
- We use Adam with betas (0.9, 0.999), epsilon 1e-8, and a constant learning
  rate. The examples set weight decay to zero and leave gradient clipping off.
- We select by minimum validation MAE after each epoch, with patience 20 in
  the examples. Improvements must exceed 1e-8, so ties retain the earlier checkpoint.

See the [method map](METHOD_MAP.md) for architecture and loss reductions.
