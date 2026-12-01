# First grouped seed-42 comparison — reported Colab results

Follow-up: the user supplied the original Colab evidence. All 42 official
reports reproduced. See the [verified artifact review](GROUPED_SEED42_REVIEW.md).
The following text preserves the initial aggregate-only interpretation.

The user supplied `dico_nli.compare --grouped` output for three Colab suites.
This is an analysis of those reported aggregates, not a new experiment or an
independent verification of their underlying artifacts. The repeated baseline
table in the message represents the same run, not a second training seed.
No local candidate training, inference or experiment scoring was performed.

All six rows report seed 42 and partition-manifest SHA-256
`76dc42e8cbba9e6fb87e6dd0ceaae4a77aa8c20b11f05da1ec9de5eefd5c23bc`.

| Recipe | Suite ID |
| --- | --- |
| base_none | `20261105T000239Z-7a8a7bd2` |
| base_balanced | `20261105T002840Z-811d5bc3` |
| nli_none | `20261105T005231Z-52a183bd` |

| Recipe | Decoder | Pooled Weighted F1 | Pooled SoftCons | Pooled HardCons | Fold F1 SD, percentage points |
| --- | --- | ---: | ---: | ---: | ---: |
| base_none | Independent | 80.5427% | 86.7906% | 81.0176% | 2.4455 |
| base_none | Joint | **80.6782%** | 91.2916% | 83.5616% | 2.4827 |
| base_balanced | Independent | 79.8210% | 86.4971% | 80.1370% | 2.3107 |
| base_balanced | Joint | 80.5480% | **91.5851%** | **83.8552%** | 1.9146 |
| nli_none | Independent | 79.8309% | 84.9315% | 79.8434% | 0.4389 |
| nli_none | Joint | 80.3225% | 90.9002% | 83.5616% | 0.6217 |

Unweighted training retains the highest observed F1 in this comparison. Balanced
joint decoding trades -0.1301 F1 points for +0.2935 points on each consistency
metric. It does not dominate unweighted training, nor does unweighted dominate
it across the official three-score profile. This is not sufficient evidence to
change the baseline or claim a reliable difference.

NLI-initialized joint decoding is -0.3557 F1 points, -0.3914 SoftCons points and
unchanged HardCons relative to unweighted joint. The planned transfer recipe did
not improve this seed's aggregate results. Its lower fold F1 SD does not show
better unseen-data performance or significance: the folds share training data,
and aggregate SDs do not supply matched fold differences or training-seed
variance. This result does not rule out every NLI model or fine-tuning recipe,
but provides no reason to promote this one or launch a broad tuning search.

Joint decoding improves all three pooled metrics within each recipe. Its F1
increments are +0.1354, +0.7270 and +0.4916 points for unweighted, balanced and
NLI-initialized training, respectively. The larger consistency gains do not
establish a substantial classification gain. Preserve both decoder outputs and
verify they reproduce from the same saved assessment logits before treating
this as independently verified evidence.

These scores must not be subtracted from the earlier 84.9783% public-dev score
as if measuring a regression on the same benchmark. The prospective protocol
uses different assessment rows, separate inner checkpoint selection, and much
smaller fit subsets than full official training. The earlier local feasibility
audit gave approximately 1,300 fit rows per fold versus 3,042 for the historical
full-train runs; confirm actual counts from the Colab partition artifacts.
The size and protocol changes can affect performance, but their individual
effects cannot be identified from this summary. Neither result is hidden-test
performance or evidence for reaching 0.95 F1.

The next step is artifact inspection, before further GPU spending. Obtain the
three completed suite folders without checkpoint weights and the frozen
partition manifest, assignments, preparation config and duplicate audit. Do not
export or evaluate the reserved holdout reference. Inspect:

- Per-fold official class precision/recall/F1, confusion matrices and paired
  prediction changes. The historical NEGATIVE_OTHER bottleneck remains a
  hypothesis for these new folds until their errors are examined.
- Matched fold F1/SoftCons/HardCons differences, rather than separate recipe SDs.
  An equal pooled HardCons score can conceal gains and losses on different pairs.
- Source model revisions, NLI head-reset metadata, actual settings, input hashes,
  completed statuses and software versions. Matching manifest and seed fields
  are useful evidence, but do not establish every control by themselves.
- Selected epochs, training/inner-selection histories and saved logits. Determine
  whether any consistent class weakness or early-stopping issue merits one
  controlled intervention; do not infer its cause from the aggregate table.

Keep `base_none` + joint as the provisional F1 reference and retain balanced
results for the consistency tradeoff. Defer NLI promotion and additional seeds
until the artifacts support a specific decision. This follows the original
conditional replication plan; it does not discard or replace the completed
runs. If replication is justified, use the same frozen partitions and matched
seeds, and report all outcomes. The reserved confirmation set remains unused.

The transcribed six-row summary and arithmetic deltas are stored under ignored
`results/analyses/20261105T012919Z-9ec05a97/`, explicitly marked user-reported.
No missing original logs, checkpoints, score files, or provenance were invented.
