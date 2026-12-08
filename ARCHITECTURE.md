# Emo-UID architecture

| Manuscript | Implementation | Role |
|---|---|---|
| Eq. (2) | `BertLanguageEncoder`, `TemporalProjector` | Dataset-specific language encoding and modality front-ends |
| Eqs. (3)-(4) | `SharedPrivateFactorization` | Shared/private decomposition, orthogonality, reconstruction, and private-cycle consistency |
| Eqs. (5)-(7) | `PrototypeGramUnity._gram_volume_logits` | Symmetric tri-modal Gram-volume contrastive learning |
| Eqs. (8)-(11) | `soft_ordinal_target`, `PrototypeGramUnity` | Soft ordinal prototype anchoring and EMA updates |
| Eq. (12) | `losses["pgu"]` | `L_PGU = L_Gram + L_sop` |
| Eq. (13) | `SharedStreamTransformer`, `DMDStylePrivateTransformer` | Three independent common-stream stacks, six directed cross-modal stacks, and three memory stacks following the DMD Transformer topology |
| Eqs. (14)-(16) | `ConsensusPool`, `DiversityClassification` | Common ordinal decision coordinate and auxiliary distributions |
| Eqs. (17)-(19) | `DiversityClassification` | Pairwise surface, tri-modal volume, and CPS |
| Eqs. (20)-(23) | `ReliabilityGatedResidualFusion` | Entropy/JSD-conditioned scalar gates and residual fusion |
| Eqs. (24)-(25) | `EmoUID.forward` | MAE task loss; `L_total = L_task + lambda_f L_fac + lambda_p L_PGU + lambda_d L_DC` |

## Computational order

1. Project each modality and factorize it into shared and private streams. Decode
   each shared-private pair, re-encode the reconstruction with its
   modality-specific private encoder, and apply private-cycle consistency.
2. Apply PGU to pooled shared representations before Transformer enhancement.
3. Enhance the three common streams with independent DMD-style self-attention
   stacks. For each private stream, attend separately to the other two
   modalities, concatenate the two directed outputs, and refine the resulting
   `2d` sequence with a modality-indexed memory Transformer.
4. Pool the enhanced streams and map them into one ordered sentiment coordinate.
5. Apply CPS to modality-indexed private distributions.
6. Estimate one reliability gate per private stream from its residual feature,
   consensus feature, entropy, and JSD from the consensus distribution.
7. Preserve the direct consensus path and add only gated private residuals.
8. Optimize the regression task and the three grouped auxiliary objectives.

## Implementation details

- The BERT encoder uses token-level hidden states and omits the pooling head.
- The private heads estimate ordinal evidence using sample-level supervision.
- The gate uses consensus-relative JSD; external evaluation groups are separate.
- The prototype bank is a buffer updated by EMA in training mode when labels
  are available.

## Parameter accounting

`EmoUID.parameter_report()` separates total and trainable parameter counts for
the language encoder and the Emo-UID core.

## Tensor conventions

- English language input: `[batch, 3, time]` containing token ids, attention
  mask, and token-type ids
- Benchmark-provided modality feature: `[batch, time, input_dimension]`
- Valid-step mask: `[batch, time]`, where `True` denotes a valid step
- Shared and pre-enhancement private stream: `[batch, time, model_dimension]`
- Enhanced private stream: `[batch, target_time, 2 * model_dimension]`
- Consensus pooled vector: `[batch, model_dimension]`
- Private pooled vector: `[batch, 2 * model_dimension]`
- Ordinal distribution: `[batch, number_of_anchors]`
- Reliability gate: `[batch, 1]`
- Sentiment prediction: `[batch, 1]`
