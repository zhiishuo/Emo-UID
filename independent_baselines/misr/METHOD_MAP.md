# MISR method map

| Paper | Code in `model.py` | Implementation |
| --- | --- | --- |
| Section 3.2 | `ModalityBranch.embedding`, `me` | Per-modality projection and two Transformer layers |
| Eq. 1 | `ve_mapping`, `mean`, `scale` | ReLU and two Transformer layers; per-token Gaussian mean and isotropic standard deviation `softplus(raw) + 1e-4` |
| Eq. 2 | `fusion_weights` | Softmax of reciprocal standard deviations over valid modalities |
| Eq. 3 | `joint_tokens`, `joint` | Weighted posterior means, then masked temporal mean |
| Eq. 4 | `gaussian_kl` | Analytic KL to the unit Gaussian, summed across modalities |
| Eq. 5 | `cma` | Analytic KL over all six directed modality pairs at overlapping valid positions |
| Eq. 6 | `z` | One reparameterized draw at training time; posterior mean by default at evaluation |
| Eq. 7 | `vd_mapping`, `vd`, `reconstruction` | ReLU, two Transformer layers and a linear head reconstruct the ME features; squared residual with gradients through both paths |
| Eq. 8 | `distribution_constraint` | Sum of normalized alignment, cross-modal alignment, and reconstruction |
| Eq. 9 | `subsets`, `environments` | Add pooled ME features for each of the eight modality subsets to the joint representation |
| Eq. 10 | `phi`, `predictor` | Shared LayerNorm after fusion; two-layer ReLU maps for representation and prediction |
| Eq. 11 | `invariant_constraint` | Population variance over the eight batch-mean L1 risks |
| Eq. 12 | `risks[0]`, `prediction` | Task loss and main prediction from the joint-only environment |
| Eq. 13 | `losses["total"]` | `SP + 0.4 * DC + IC` with default weights |

We use width 128, four heads, FFN width 512, post-norm, dropout 0.1, and
sinusoidal positions by default. For KL and reconstruction, we sum latent
coordinates, average valid positions per utterance, then average the batch.
Reconstruction losses are summed over modalities.

## Model interface

```python
from misr.model import MISR, MISRConfig

model = MISR(MISRConfig())
output = model(language, audio, vision, masks=masks, labels=labels)
output["losses"]["total"].backward()
```

Pass aligned float tensors `[B,T,D]` on the same device and dtype; default
MOSI widths are 768/5/20. The language input is contextual BERT output. Optional
`masks` maps `language`, `audio`, and `vision` to boolean `[B,T]` tensors
(`True` for valid positions); omitted masks mark all positions valid. Each
modality pair needs valid overlap in each utterance. Optional `labels` are
continuous sample-level targets of shape `[B]` or `[B,1]`.

The output includes `prediction`, fusion weights, joint and invariant
representations, environment predictions, and named losses. Supplying labels
also computes environment risks and the total loss.
