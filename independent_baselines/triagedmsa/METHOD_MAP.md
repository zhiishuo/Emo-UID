# TriagedMSA method map

| Paper | Code in `model.py` | Implementation |
| --- | --- | --- |
| Eqs. 1–4 | `Encoder` | Contextual text projection, self-attention, and ReLU feed-forward layer; A/V use packed bidirectional LSTMs, sinusoidal positions, self-attention, residual normalization, and a feed-forward layer |
| Eqs. 6–8 | `SDT` | Flatten three pairwise temporal similarity matrices, zero-padded to `max_length`, then project with linear and tanh layers to a scalar |
| SDT routing | `TriagedMSA.forward` | Compute both branches and select SSA when the predicted score is negative, SCA otherwise; supervise the score with triage MAE |
| Eqs. 9–11, Fig. 4 | `SSA` | Each projected head attends to every head, including itself; share Q/K/V maps across pairs, concatenate pair outputs, and apply MLP softmax weights per query head and time step |
| Eqs. 12–14 | `SCA` | Separate text projections query audio and vision; add aligned nontext residuals, concatenate, and project |
| Eqs. 15–16 | `APD.set_references` | Compute class means from pooled fused training features; labels ≥0 are positive |
| Eq. 17 | `APD.forward` | Each modality queries the full fused sequence; project, batch-normalize valid tokens, then mean-pool |
| Eq. 18 | `APD.infer_targets` | Compare pooled mapped features to class references using squared Euclidean distances and epsilon 1e-8 |
| Eq. 19 | `APD.forward` | Sum three L1 consistency terms, averaging features and valid positions per sample, then the batch |
| Eq. 20 / Algorithm 1 | `APD.infer_targets` | Use Algorithm 1's strict sign product <0 for disagreement; zero counts as agreement |
| Eq. 21 | `APD.smooth_targets` | Initialize targets to zero; use `((n-1)*previous + raw)/(n+1)` from epoch 2 |
| Eqs. 5, 22, 23 | `losses` | Use positive sentiment MAE, positive triage MAE, and consistency with unit weights |

## Model interface

`TriagedMSA(language_dim=768, audio_dim=5, vision_dim=20, hidden=256, heads=2,
dropout=0.5, max_length=50)` defaults to MOSI feature widths. The core uses one
layer per encoder stage and takes contextual language features as input.

Pass aligned float tensors `[B,T,D]` with `T <= max_length`. Optional `masks`
is one boolean `[B,T]` tensor or a tuple of three such tensors (`True` means
valid). Use right padding and at least one valid token for each sample and
modality; training batch normalization requires at least two valid tokens per
modality across the batch. Supervised training requires sample-level
`labels [B]` and cached `relationship_targets [B]` in [-1, 1].

Outputs include sentiment predictions, triage scores and routing flags, SSA
weights, pooled fused and shared features, and named losses. APD polarities and
raw targets become available after class references are set. Use the
[train-only APD lifecycle](FULL_TRAIN_PROTOCOL.md#apd-integration) to refresh
targets; keep references fixed during validation and test.
