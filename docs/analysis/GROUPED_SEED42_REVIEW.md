# Verified grouped CV results for English Track 1, seed 42

**Keep unweighted DeBERTa-v3-base with joint decoding as the Weighted F1 reference.**
It scored 80.68% Weighted F1, 91.29% SoftCons and 83.56% HardCons across the 2,430 outer
assessment examples. Balancing traded 0.13 F1 points for three additional fully correct
reversible pairs. The NLI-initialized recipe lost 0.36 F1 points and had the same number
of fully correct pairs. The evidence supports a low-cost test of the fixed ensemble
before committing to additional GPU fits.

**Ensemble follow-up.** The subsequent Colab comparison puts mean logits + joint at
80.89% Weighted F1. The reported gain varies by fold. See the follow-up at the end for
the three-metric comparison, its evidence status, and the next decision.

The source was the user's Colab export `dico-cv-review-8e941789.zip`, SHA-256
`285521726e7e16e140784db88daf671234846e4ee50bab7d3cb377a0e02b45f9`.
Its 544 files include source snapshots, configs, histories, saved logits, predictions,
and score reports. The manifest hash shared by the three suites is
`76dc42e8cbba9e6fb87e6dd0ceaae4a77aa8c20b11f05da1ec9de5eefd5c23bc`.

| Recipe | Completed Colab suite | Initialization | Best epochs, folds 0/1/2 |
| --- | --- | --- | --- |
| base_none | `20261105T000239Z-7a8a7bd2` | Original base, ordinary output head | 4 / 4 / 7 |
| base_balanced | `20261105T002840Z-811d5bc3` | Same base, balanced loss | 4 / 8 / 3 |
| nli_none | `20261105T005231Z-52a183bd` | NLI-pretrained, fresh four-label head | 4 / 3 / 5 |

**Verification.** Starting from the pinned organizer train CSV and reference, I
reconstructed the three fit, selection and assessment subsets, including their
references, from the frozen assignments. All 18 CSV hashes matched the partition
manifest. The training configs point to the fit and selection hashes, and each
assessment logit file matches its recorded input, reference and checkpoint-run config.
Every outer example occurs exactly once, source IDs and reconstructed duplicate
components stay together, and all 612 reserved IDs are absent from fit, selection,
and outer predictions. The review did not evaluate the reservation.

| Actual Colab fold | Fit | Inner selection | Outer assessment |
| --- | ---: | ---: | ---: |
| 0 | 1,287 | 327 | 816 |
| 1 | 1,278 | 337 | 815 |
| 2 | 1,322 | 309 | 799 |

These frozen Colab counts supersede the earlier local partition-size estimate.
The official training split contains 3,042 rows. Public train/dev have disjoint
source and instance IDs, with the previously documented text overlap preserved.
Auditing the case-folded, normalized phrase pairs and their near matches reproduced
the supplied component assignment. This lexical check covers the specified rule.
Pretraining contamination and semantically equivalent paraphrases remain open questions.

For every checkpoint, both selection and outer predictions reproduced from the
corresponding logit matrix on label-free participant inputs. All 36 prediction CSVs
preserved row order, IDs and the exact two columns. The unmodified cached organizer
scorer matched every **full score report** across 18 inner, 18 outer-fold and six
pooled evaluations. The concatenated fold predictions reproduced each pooled file.
The grouped comparison command reproduced the six previously reported rows.
All nine histories selected the first maximum of inner independent Weighted F1.
The suite and child source snapshots passed their declared hashes, and their
software manifests matched one another. The scorer file hashes matched the local
pinned evaluator. No archive-supplied code was executed to verify the results.

Each config records seed 42, batch 8, maximum length 128, learning rate 2e-5,
eight maximum epochs and patience three. The base revision was
`8ccc9b6f36199bec6961081d44eb72fb3f7353f3`. The NLI revision was
`6f5cf0a2b59cabb106aca4c287eed12e357e90eb`, with a recorded fresh linear head.
The recorded environment includes Tesla T4, PyTorch 2.11.0+cu130, Transformers 4.57.6
and scikit-learn 1.6.1. These are Colab metadata. Checkpoint weights stayed on
Drive, so independent verification begins at the exported logits.

| Recipe | Decoder | Weighted F1 | SoftCons | HardCons |
| --- | --- | ---: | ---: | ---: |
| base_none | Independent | 80.54% | 86.79% | 81.02% |
| base_none | Joint | **80.68%** | 91.29% | 83.56% |
| base_balanced | Independent | 79.82% | 86.50% | 80.14% |
| base_balanced | Joint | 80.55% | **91.59%** | **83.86%** |
| nli_none | Independent | 79.83% | 84.93% | 79.84% |
| nli_none | Joint | 80.32% | 90.90% | 83.56% |

**Where the models differ.** Of the baseline's 475 joint-decoding errors,
317 (66.7%) cross the NEGATIVE_OTHER boundary, 148 confuse equivalence with
directional entailment, and 10 directly swap entailment direction. In every fold,
the negative boundary accounted for more than half of baseline errors (105/183,
98/140 and 114/152). Among 386 genuine NEGATIVE_OTHER rows, the baseline recognized
247 and missed 139. It also incorrectly rejected 178 valid inference rows.

| Gold class | Support | Baseline joint P / R / F1 (%) | Balanced joint F1 (%) | NLI joint F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| EQUIVALENCE | 672 | 79.77 / 82.74 / 81.23 | 81.61 | **83.30** |
| FORWARD_ENTAILMENT | 686 | 88.21 / 83.97 / 86.03 | 85.99 | 85.38 |
| BACKWARD_ENTAILMENT | 686 | 87.94 / 83.97 / 85.91 | 85.55 | 84.39 |
| NEGATIVE_OTHER | 386 | 58.12 / 63.99 / **60.91** | 60.15 | 58.94 |

| Gold / predicted, baseline joint | E | F | B | N |
| --- | ---: | ---: | ---: | ---: |
| E | 556 | 29 | 29 | 58 |
| F | 45 | 576 | 5 | 60 |
| B | 45 | 5 | 576 | 60 |
| N | 51 | 43 | 45 | 247 |

Balancing reduced valid rows rejected as other from 178 to 172, but recognized
seven fewer genuine other rows (240 versus 247). NLI improved equivalence F1 by
2.07 points, primarily through greater precision, while equivalence recall fell.
It recognized 239 genuine other rows and rejected 186 valid rows as other.
The negative-boundary error counts were 317, 318 and 333 across the three joint
models. The prior public-dev diagnosis therefore generalizes to these outer folds.

| Candidate vs base_none, joint | Fold 0 ΔF1 | Fold 1 ΔF1 | Fold 2 ΔF1 | Pooled ΔF1 | Conditional 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| Balanced | +1.28 | +0.12 | −1.89 | −0.13 | [−1.41, +1.19] |
| NLI-initialized | +1.73 | −2.19 | −0.75 | −0.36 | [−2.13, +1.42] |

All deltas are percentage points. The percentile bootstrap used 10,000 paired
resamples with RNG seed 2027, sampling duplicate/source components within each
outer fold. It preserved both directions of each pair and compared the same
rows for both models. There were 1,372 assessment components and 1,022 reversible
gold pairs. Intervals condition on these trained checkpoints and provide no estimate
of seed variance. For both candidates, the corresponding SoftCons and HardCons
intervals also include zero.

The balanced model changed 194 labels, fixing 80 baseline errors and damaging
81 correct answers. The remaining 33 changed from one wrong label to another.
It fixed 30 fully scored pairs and lost 27. NLI changed 334 labels, fixing 137
and damaging 145, with 52 wrong-to-wrong changes. Its identical HardCons hides
52 fixed pairs and 52 lost pairs. All three joint models missed the same 295 rows.
These counts measure overlap between existing errors. Only an actual ensemble
test can establish whether pooling the available scores resolves disagreements.

For the baseline, joint decoding completed 26 additional reversible pairs
(828 to 854 out of 1,022) and lost none. SoftCons increased by 4.50 points
and HardCons by 2.54 points. The net item gain was four correct rows, or +0.14
Weighted F1 points. The conditional interval for that F1 delta was [−0.39, +0.66].
Balanced and NLI recipes gained +0.73 and +0.49 F1 points respectively with joint
decoding. Consistency is a clearer benefit than baseline item-level accuracy.

The baseline's best inner F1 spanned 80.97–81.99%. Its final mean training
loss spanned 0.015–0.024, but 281 of its 479 independent outer errors had raw
maximum softmax ≥99%. Similar errors occurred for balanced (267/494) and NLI
(201/496). This is evidence for caution in interpreting confidence. The histories
provide no universal best epoch or evidence that retuning a threshold would help.
One raw ordered phrase-pair key among search rows had conflicting gold labels
under different source IDs. Its two rows stayed grouped and the labels were
preserved. This isolated conflict cannot explain the bulk of errors.

**Next Colab experiment.** Keep the same frozen folds and use the planned
50/50 combination of base_none and base_balanced. Report equal mean logits
and equal mean probabilities, with independent and joint decoding for each.
Compare all three official metrics against the same-seed baselines and inspect
NEGATIVE_OTHER precision/recall. No weights or thresholds are fitted. The
prepared Colab command reads existing logits and verifies source hashes and IDs.
It writes new result directories with configs, source snapshots, pooled and fold
predictions, official reports and links to the six member checkpoints.

This applies the previously proposed equal-weight experiment to the grouped
search data in place of another public-dev selection pass. Treat it as exploratory
because the comparison is motivated in part by these observed outer results.
If it shows a meaningful F1 benefit across folds and warrants a second deployed
checkpoint, replicate the same pair of recipes and fixed combination at seeds
43 and 44 before considering one locked confirmation comparison. An isolated
gain on a fold or seed does not justify promotion. If pooling fails, retain
the single baseline and consider the already proposed, single regularization
ablation in a separate trial.

The 84.98% historical public-dev F1 involved full official training and dev-based
checkpoint selection. The present 80.68% study uses smaller fits and different
assessment rows. Both numbers describe their own protocols. The experiment
supports neither a 0.95 target estimate nor a leaderboard placement.

The ignored local review directory is `results/analyses/20261105T041035Z-2af1a26c/`. It holds the extracted
evidence, archive checksum, reconstruction hashes checked by `verify.py`,
official rescoring outputs, comparison CSV, full per-class/fold tables,
histories, paired diagnostics and row-level analysis. The earlier summary is
preserved for provenance. [Initial reported comparison](GROUPED_SEED42_REPORTED.md)

Local verification also included 41 passing offline CPU tests, Ruff lint and
format checks. The added ensemble test uses synthetic scores and checks that
changed member logits fail validation. The user subsequently ran the real
ensemble evaluation on Colab and supplied the comparison below.

**Reported ensemble follow-up.** Both planned 50/50 methods completed on Colab.
The user supplied the grouped comparison output for the same seed and partition
hash. The member checkpoints and base_none predictions were verified above.
The ensemble values below come from that output. Independent reproduction of
the two new suite reports is pending.

| Method | Decoder | Weighted F1 | SoftCons | HardCons |
| --- | --- | ---: | ---: | ---: |
| Unweighted baseline | Independent | 80.543% | 86.791% | 81.018% |
| Mean logits | Independent | 80.608% | 87.573% | 81.605% |
| Mean probabilities | Independent | 80.486% | 87.476% | 81.409% |
| Unweighted baseline | Joint | 80.678% | 91.292% | 83.562% |
| Mean logits | Joint | **80.886%** | 91.487% | **83.953%** |
| Mean probabilities | Joint | 80.715% | **91.585%** | 83.757% |

With joint decoding, mean logits (`20261105T052311Z-79bef952`) adds 0.208
Weighted F1 points, 0.196 SoftCons points and 0.391 HardCons points versus
base_none. Of 1,022 reversible pairs, this corresponds to 935 soft-consistent
and 858 fully correct versus 933 and 854. Mean probabilities
(`20261105T052332Z-ad7420c4`) adds 0.037 F1 points, 0.294 SoftCons points and
0.196 HardCons points. Pair-count differences are net changes. Item-level fixes,
losses and per-class effects require the saved predictions.

The fold summary already establishes a mixed F1 result. For three folds with
mean m and sample SD s, every fold score is at least m − 2s/√3. For mean logits
this lower bound is 79.016%. The verified baseline on fold 0 was 77.863%, so
fold 0 improved by at least 1.153 points. The sum of all three fold gains,
computed from the two macro fold means, is only +0.555 points. At least one
other fold therefore lost F1. The probability ensemble has the same pattern,
using a fold-0 gain of at least 0.606 points and a sum of only +0.072 points.
These are bounds, not reconstructed per-fold measurements.

Retain base_none + joint as the single-checkpoint reference. Defer seeds 43/44
and keep the confirmation set reserved. Inspect the three paired F1 deltas,
fixed and lost answers, NEGATIVE_OTHER precision and recall, and the paired
component-bootstrap interval before deciding whether the two-checkpoint cost
merits replication. The previous intervals for other recipes do not apply to
these ensembles. A small gain on one seed provides limited evidence about
hidden-test performance.

The user-reported metrics, calculations and read-only diagnostic cell are under
`results/analyses/20261105T052639Z-0c0b1b2d/`. The cell reproduced the earlier verified paired results on the
three single-model suites. The user subsequently ran the ensemble diagnostic on Colab.

**Decision after the paired ensemble diagnostic.** Retain the unweighted single
checkpoint and close this ensemble branch. Both pooling rules improved fold 0
and lost F1 on each of the other two folds. Neither meets the protocol's
requirement for a gain that carries across folds and warrants a second model.

| Joint recipe vs base_none | Fold 0 ΔF1 | Fold 1 ΔF1 | Fold 2 ΔF1 | Pooled ΔF1 [95% interval] | Fixed / lost |
| --- | ---: | ---: | ---: | --- | ---: |
| Mean logits | +1.380 | −0.150 | −0.675 | +0.208 [−0.660, +1.089] | 39 / 33 |
| Mean probabilities | +0.756 | −0.150 | −0.533 | +0.037 [−0.794, +0.865] | 34 / 32 |

These are percentage-point differences from the user-supplied Colab diagnostics.
The paired percentile intervals resample source/duplicate components within each
fold and condition on the seed-42 checkpoints. Both include zero. They allow a
modest benefit or harm and do not establish equivalence.

| Joint recipe | NEGATIVE_OTHER P / R / F1 (%) | Valid rows called other | Genuine other rows missed |
| --- | --- | ---: | ---: |
| base_none | 58.118 / 63.990 / 60.912 | 178 | 139 |
| Mean logits | 58.473 / 63.472 / 60.870 | 174 | 141 |
| Mean probabilities | 58.753 / 63.472 / 61.021 | 172 | 141 |

Mean logits gained four fully correct reversible pairs (eight correct ordered
rows) and recognized two fewer genuine other rows. That accounts for all six net
correct answers. Probability pooling gained two fully correct pairs and also
recognized two fewer other rows, for two net correct answers. Both improve
precision slightly at the expense of negative recall. These observed gains
provide insufficient justification for further ensemble seed runs.

**Next controlled trial.** Test the previously proposed 0.05 label smoothing in
the unweighted base recipe. The baseline assigned at least 99% softmax confidence
to 281 wrong independent predictions. This motivates testing overconfidence as
one possible training issue. The effect on classification and the other-class
boundary is unknown. With four labels, the smoothed training target assigns
0.9625 to the gold label and 0.0125 to each other label.

The follow-up recipe is `base_none_ls005` in `configs/grouped_smoothing.json`.
The pinned model, training settings, seed 42, frozen folds, inner independent-F1
selection and two final decoders match the existing base_none comparison. The
only new training flag is `--label-smoothing 0.05`. Run three fits on Colab and
reuse the existing baseline. The reserved holdout remains outside scoring.
Treat this as one exploratory trial. Consider further seeds only for a positive
pooled joint F1 delta with gains on at least two folds, sufficient practical
benefit, and an acceptable consistency/NEGATIVE_OTHER profile. An inconclusive
result ends this ablation without a smoothing-value sweep.

The one-cell Colab launcher is
`results/analyses/20261105T053912Z-b736798c/NEXT_SMOOTHING_COLAB_CELL.txt`. It stages a separate source copy,
checks the trainer patch and baseline settings, and avoids repeating a completed
matching suite.

### Smoothing result

The user reported completion of suite `20261130T232522Z-d6e1ae2c` on a
Colab T4 with the frozen seed-42 protocol. Pooled joint scores were
80.676% Weighted F1, 89.824% SoftCons and 83.366% HardCons. Relative to
base_none these are −0.002, −1.468 and −0.196 percentage points using the
reported rounded scores. The F1 changes on folds 0/1/2 were −0.260, +0.161
and −0.036 points. NEGATIVE_OTHER precision fell from 58.118% to 54.386%
and recall rose from 63.990% to 64.249%. This concludes the smoothing trial.
The smoothing figures are transcribed from Colab output.

### DeBERTa-v3-large trial closed at the Colab session limit

**Why we tried it.** The unweighted base model incorrectly rejected 178 valid
inference rows and missed 139 genuine NEGATIVE_OTHER rows. Together these
accounted for 317 of its 475 outer-fold errors. Changing class weights, averaging
two base models and smoothing the targets had produced little reproducible
movement at that boundary. We tested whether a larger encoder could distinguish
the underlying phrase relations more accurately.

**How we designed the comparison.** The notebook replaced the base encoder with
pinned DeBERTa-v3-large and reused the baseline's three frozen folds, seed 42,
batch size eight and unweighted loss. It enabled activation checkpointing to
reduce memory use. Each fit selected its checkpoint by inner independent F1.
The planned assessment used joint F1, SoftCons and HardCons on all three outer
folds. This design allowed direct comparison with the completed base run.
[Recipe](../../configs/grouped_large.json) · [Archived notebook](../../notebooks/track1_large_colab.ipynb)

**What happened.** The team reported that the three-fold run did not finish
within its two-hour Google Colab session. The report does not establish how many
folds finished or how much additional time the suite needed. Pooled F1, SoftCons
and HardCons are therefore unavailable for this trial.

**Decision.** A candidate had to be affordable to evaluate across three folds
before spending further sessions on seed replication. The larger encoder
exceeded that budget at the first stage. Splitting the trial across sessions
would add checkpoint management and recovery work for a gain we had yet to
measure. We closed this line of work and retained the base-model recipes. The
outcome establishes a compute constraint for this project. The larger encoder's
relative accuracy remains unknown.
