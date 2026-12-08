# Discrepancy evaluation data

The [`data/`](data/) directory contains the aggregate CSVs for Fig. 3. The
figure uses a modality-score range, `max(t, a, v) - min(t, a, v)`, with the
following score sources:

| Dataset | Modality scores | CSV |
| --- | --- | --- |
| CH-SIMS | Official unimodal sentiment annotations | [`ch_sims_bin_results.csv`](data/ch_sims_bin_results.csv) |
| CH-SIMS v2.0 | Official unimodal sentiment annotations | [`ch_sims_v2_bin_results.csv`](data/ch_sims_v2_bin_results.csv) |
| CMU-MOSI | Modality predictions from a fixed DMD reference | [`mosi_bin_results.csv`](data/mosi_bin_results.csv) |
| CMU-MOSEI | Modality predictions from a fixed DMD reference | [`mosei_bin_results.csv`](data/mosei_bin_results.csv) |

- `discrepancy_coordinate` is the x-axis position; `sample_count` and `mae`
  refer to the displayed group.
- [`protocol_overview.csv`](data/protocol_overview.csv) summarizes group
  definitions and displayed sample counts.
- [`highest_displayed_bin.csv`](data/highest_displayed_bin.csv) selects the
  largest displayed coordinate for MISR, TriagedMSA, and Emo-UID per dataset.
- [`aggregate_manifest.json`](aggregate_manifest.json) records model aliases
  and file hashes.

Obtain benchmark data from its original providers. To build new sample-level
groups, use the [toolkit](README.md) and fix the reference scores and intervals
before comparing models.
