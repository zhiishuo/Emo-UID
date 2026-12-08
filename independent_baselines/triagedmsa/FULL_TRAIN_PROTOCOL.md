# TriagedMSA training protocol

Paper settings: Section IV.A and Table I. See the [baseline references](../README.md).
See [example configs](../configs/) and the [JSON settings](FULL_TRAIN_PROTOCOL.json).

| Setting | MOSI | MOSEI |
| --- | --- | --- |
| Learning rate | 1e-4 | 1e-4 |
| Batch size | 128 | 128 |
| Hidden size | 256 | 256 |
| Attention heads | 2 | 4 |
| Dropout | 0.5 | 0.7 |
| Epoch cap | 50 | 50 |
| Early stop (Table I) | 20 | 20 |

## Runner choices

- We use Adam with betas (0.9, 0.999), epsilon 1e-8, and a constant learning
  rate. The examples set weight decay to zero and leave gradient clipping off.
- We fine-tune all BERT parameters at 1e-4 in the examples.
- We select by minimum validation MAE after each epoch, with patience 20 in
  the examples. Improvements must exceed 1e-8, so ties retain the earlier checkpoint.
- We initialize APD targets to zero and refresh them for the next epoch using two
  fixed-weight passes over the training split. We use unit weights for sentiment
  MAE, triage MAE, and consistency loss.

## APD integration

```python
from triagedmsa.lifecycle import APDCache, refresh_apd_cache

cache = APDCache.initialize(train_ids)
# Each training batch uses relationship_targets=cache.for_ids(batch_ids, device=device).
cache = refresh_apd_cache(
    core, batches, forward, cache=cache, train_labels=train_labels,
    completed_epoch=cache.epoch, source_split="train",
)
```

`batches()` yields `(sample_ids, payload)`, covering every train ID once per
pass. `forward(core, payload)` returns the core output with `fused` and `shared`
tensors. Keep external BERT in eval mode with fixed weights during both passes,
and supply labels in `train_ids` order. The helper computes class references on
the first pass and smooths updated targets on the second using Eq. 21. Save
`cache.state_dict()` alongside the model, optimizer, and RNG state; restore it
with `APDCache.from_state_dict()`. For integer tensor IDs, see `refresh_apd`.
