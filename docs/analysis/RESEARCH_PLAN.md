# Evidence review and prospective improvement protocol — 4 November 2026

Follow-up: the user has now supplied the first three Colab grouped-CV summaries.
See [the verified seed-42 comparison](GROUPED_SEED42_REVIEW.md). NLI transfer
fell below the unweighted baseline on pooled F1. The
plan and pre-experiment evidence below are retained as the original record.

The best observed model remains **unweighted DeBERTa-v3-base with joint decoding:
84.9783% Weighted F1, 90.6137% SoftCons, 85.9206% HardCons** on public English
development data. There is no demonstrated new model improvement, no verified
leaderboard placement, and no evidence yet supporting 0.95 F1. New candidate
experiments are prepared for **Google Colab**, at the user's request. None was
run locally. Local work comprised historical-result verification, data auditing,
implementation, and explicitly synthetic CPU tests.

The unmodified organizer evaluator reproduced all four archived score reports.
The extended comparison command also verified the archived evidence manifest:

```bash
python -m dico_nli.compare --archived-dir docs/experiments
```

| Training / seed 42 | Decoder | Weighted F1 | SoftCons | HardCons |
| --- | --- | ---: | ---: | ---: |
| Balanced | Independent | 84.5184% | 88.8087% | 85.1986% |
| Balanced | Joint | 83.8441% | 90.6137% | 85.9206% |
| Unweighted | Independent | 84.2641% | 88.0866% | 83.7545% |
| Unweighted | Joint | **84.9783%** | **90.6137%** | **85.9206%** |
| Fixed equal-weight ensembles | Both | Not run | Not run | Not run |
| NLI-initialized model / grouped CV | Both | Not run | Not run | Not run |

The previous best-to-best gain is only 0.4599 percentage points. Its paired
source-group bootstrap interval is approximately -1.89 to +2.79 points; the
joint-to-joint comparison is +1.1342 points with interval -1.41 to +3.72. Both
include zero. These are conditional sampling intervals for selected dev
checkpoints, not seed variance, selection-adjusted significance, or hidden-test
intervals. Two checkpoints at one seed cannot establish reproducible superiority.

For the unweighted joint model, official class diagnostics are:

| Gold class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| EQUIVALENCE | 174 | 85.71% | 82.76% | 84.21% |
| FORWARD_ENTAILMENT | 190 | 92.74% | 87.37% | 89.97% |
| BACKWARD_ENTAILMENT | 190 | 92.74% | 87.37% | 89.97% |
| NEGATIVE_OTHER | 106 | 61.19% | 77.36% | 68.33% |

The corresponding confusion matrix has gold labels in rows and predictions in
columns (E = equivalence, F/B = forward/backward, N = negative/other):

| Gold \ Predicted | E | F | B | N |
| --- | ---: | ---: | ---: | ---: |
| E | 144 | 4 | 4 | 22 |
| F | 7 | 166 | 2 | 15 |
| B | 7 | 2 | 166 | 15 |
| N | 10 | 7 | 7 | 82 |

Of 102 errors, 76 cross the negative/other boundary, 22 confuse equivalence and
entailment, and only four directly reverse entailment direction. Of 39 incorrect
reversible pairs, 26 are predicted negative/negative. Forcing every pair into
one of the three inference relations would exploit this release's pairing
pattern and is excluded. NEGATIVE_OTHER singleton status is not a predictive
feature. The ordinary decoder still checks actual reversed texts/languages;
gold labels and `reverse_pair_id` are used only in scoring.

Removing class balancing did **not** reduce false other assignments: both joint
models reject 52 valid inference rows. Its observed gain came from recognizing
seven additional true other examples. Repeating the rejected false-rejection
explanation would contradict the evidence. Joint decoding helps the unweighted
checkpoint but hurts balanced item F1; increasing consistency alone is not a
successful accuracy intervention. Nine reversible pairs improved and nine
regressed between the two joint models.

Training loss falls to 0.0141 in the unweighted run while dev performance peaks
at epoch 4 and deteriorates later. Eighty-four wrong independent predictions
have raw maximum softmax >=99%. This supports testing regularization and richer
semantic initialization; it does not establish their effect. Temperature scaling
alone cannot change independent argmax, and a common positive temperature cannot
change the existing summed-logit joint argmax. Calibration may improve confidence
estimation, but is not itself an F1 gain. No dev threshold fitting is proposed.

Evidence covers English Track 1 only. There are no Spanish, Basque or mixed-track
runs to compare. Multilingual transfer could help those tracks, but an English
gain cannot be assumed. Sentence-level NLI labels also do not map directly to
this four-way phrase task: equivalence requires mutual inference, backward
entailment reverses direction, and NEGATIVE_OTHER includes more than a standard
contradiction label.

The ranked hypotheses below were specified before running any new candidate.
Expected impact is qualitative; numerical gain forecasts would be unsupported.

| Priority | Hypothesis / controlled change | Evidence and confidence | Compute / complexity | Main risk and decision |
| --- | --- | --- | --- | --- |
| Prerequisite | Grouped outer CV with separate inner checkpoint selection and prospective holdout | High confidence that it improves measurement, not model scores | 3 fits per recipe/seed; moderate tooling | Less training data than full release; never compare its absolute F1 directly with public-dev F1 |
| 1, cheapest | Fixed 50/50 balanced+unweighted ensemble, comparing mean logits and mean probabilities | Complementary fixes exist, but 83 joint errors overlap; modest confidence in useful gains | No training for archived-dev screen; two checkpoints at deployment | Two methods and selected dev checkpoints still create selection bias; exploratory only, no production adoption without new-fold/seed confirmation |
| 2, highest model upside | NLI-pretrained DeBERTa-base, fresh four-label head; all other settings matched to base_none | Semantic boundary dominates; plausible but untested transfer | Same backbone scale, 3 fits/seed; small loader change | Domain/label mismatch and possible inherited contamination; document external resources, retain ordinary baseline |
| 3 | Balanced versus unweighted on identical grouped folds, then matched seeds 43/44 | Existing gain is uncertain and decoder-dependent | 3 fits per recipe/seed; low complexity | Do not cherry-pick seeds or reuse dev as an independent test |
| 4 | One mild regularization ablation after the above, e.g. label smoothing 0.05 versus 0 | Low train loss and overconfidence motivate it; low confidence in F1 gain | Another matched set of fits; small future change | Can reduce minority-class discrimination; not implemented or enabled now |
| 5 | Stronger/language-appropriate backbone or explicit paired consistency objective | Low present confidence; direct swaps already rare | Larger models or extra passes; higher complexity | More compute and tuning; defer until simpler controlled trials establish headroom |

The proposed English transfer checkpoint is
[`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli),
pinned to `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`. Its card declares
MultiNLI, FEVER-NLI and ANLI training and an MIT license. The new
`--reset-classifier` flag loads the pretrained model, retains its encoder/pooler,
and initializes the entire final linear layer for the four task labels. It
does not silently ignore arbitrary shape mismatches or reinterpret three NLI
output rows as task labels. Tiny local BERT and DeBERTa tests check exact encoder
preservation, finite backward passes, and four-label save/reload. Full downloaded
checkpoint loading and Colab training remain untested.

For a later multilingual experiment,
[`mDeBERTa-v3-base-mnli-xnli`](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)
is a documented candidate, not a current English recommendation. The model card
describes MNLI and XNLI development-data training. All translations and variants
must share source-group assignments across tracks; do not pool language rows
before auditing that linkage. Larger
[`DeBERTa-v3-large`](https://huggingface.co/microsoft/deberta-v3-large)
is another future capacity trial, not evidence of a gain on this task.

The official [task rules](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/)
currently permit external resources subject to final restrictions and require
their disclosure. Hidden evaluation labels cannot be used; the official result
is a three-score profile. PhrasIS auxiliary-use policy still needs care, so no
PhrasIS/raw iSTS ingestion, retrieval, or new external dataset is added here.
Recheck the rules before the final competition phase. The supplied CodaBench
page returned unusable content during this review; an approximate eighth-place
claim was not independently verified or used for selection.

The new lexical audit uses source IDs plus normalized unordered phrase pairs
(NFKC, casefold, word tokens). A near-match edge requires >=0.92 character
similarity on **both** phrases with matching languages, in either orientation.
Connected components keep transitive matches together. Across public train/dev
there are 2,143 source IDs, 2,082 resulting components, 40 repeated normalized
pair keys and 15 near-match candidate links. Eight normalized keys and six
near-match links cross the official split, extending the known four raw exact
duplicates. These categories overlap and must not be added as independent counts.
Some near matches change meaningful morphology; they are conservative grouping
edges, not label corrections. Semantic paraphrases, unknown translation links
and pretraining overlap are not exhausted by this audit.

Official rows, IDs and splits remain intact. Only prospective partitions of the
official **training** release are created for CV. A feasibility check with the
declared seed reserves 612 training rows and leaves 2,430 for search. The three
outer assessments contain 811/809/810 rows; their fit/inner-selection counts
are 1,292/327, 1,294/327 and 1,306/314. All partitions contain all four classes.
Groups connected to public dev are ineligible for reservation. Preparation on
Colab freezes assignments and file hashes; all recipes and seeds reuse them.

The reservation is **prospective, not historically untouched**: old checkpoints
trained on all official train rows, and earlier hypotheses used public dev.
Do not initialize prospective runs from either old task checkpoint. Start from
the pinned external backbone. Existing dev logits cannot validate the new
holdout. A genuinely new independent final test remains the strongest future
generalization check.

The controlled protocol is:

1. Freeze partitions once and retain the manifest on Drive. Never regenerate
   splits in response to scores. Keep the reserved reference out of experiment
   commands. No holdout metrics or error examples are produced by the runner.
2. Run `base_none`, `base_balanced`, then `nli_none` on the same three folds at
   seed 42. Each fit uses only its fit CSV; early stopping uses independent
   Weighted F1 on inner selection. Outer assessment never selects checkpoints.
3. Evaluate independent and joint decoding from one checkpoint and one saved
   assessment-logit matrix. Preserve participant order and `instance_id,label`.
   Score each fold and the pooled out-of-fold predictions with the official
   evaluator; retain per-class reports and confusion matrices.
4. Compare matched fold differences and all three metrics. The pooled score and
   mean fold score answer different questions; report both. Fold standard
   deviation is descriptive because the training subsets overlap.
5. Repeat the baseline and a promising candidate at seeds 43 and 44. Include
   every run. Require consistent direction across seeds/folds, no unexplained
   class or consistency regression, and a benefit that warrants compute cost.
   An optional cluster bootstrap is conditional on fitted models, not a substitute
   for seeds or an independent test. No reliable improvement claim yet.
6. Lock model, decoder, hyperparameters and seed policy before one confirmation
   comparison. Train anew on `confirmation/fit.csv`, select only on
   `confirmation/selection.csv`, and assess the reserved set once. No automatic
   holdout command is provided to discourage accidental repeated evaluation.
   If the comparison fails, report that outcome; do not tune on the reservation.
7. After confirmation, a final full-official-train fit may use the predeclared
   epoch/selection policy and report public dev descriptively. Do not call that
   dev score untouched validation. Hidden-test predictions need no reference.

The current best reproducible *observed recipe* is unchanged: base revision
`8ccc9b6f36199bec6961081d44eb72fb3f7353f3`, seed 42, batch 8, max length 128,
learning rate 2e-5, weight decay .01, warmup .1, max 8 epochs, patience 3,
unweighted loss, independent-dev-F1 selection (epoch 4), then joint decoding.
The original weights remain external in the owner's Drive. Reproduction of
saved metrics is verified; exact cross-device training determinism is not.

See [the Colab guide](../COLAB_RESEARCH.md) for executable commands and the
unpublished source bundle. New infrastructure is retained as optional research
tooling. No unvalidated model or decoder becomes the default, and no poor
candidate is promoted simply because it was implemented. Generated audits and
experiments remain under ignored `results/`; no push or competition submission
was performed.

Verification on this Mac: **40 CPU tests passed** with Hugging Face networking
disabled, including the existing tiny training/reload/unlabeled-inference test,
new head adaptation checks, and a synthetic stubbed fold-runner check using the
real official scorer. Ruff lint/format, dependency consistency and Git whitespace
checks passed. These are software checks, not task-model experiments. CUDA is
unavailable locally; actual pretrained NLI loading, Colab GPU execution, runtime
cost, cross-seed robustness and confirmation performance remain unmeasured.

Regenerated historical evidence is in ignored
`results/analyses/20261104T231352Z-6ca9c412/`; the data-only audit is in
`results/audits/20261104T232216Z-4a775190/`, and test output is in
`results/audits/research_checks.xml`. These local paths are provenance for this
review, not newly published experiment snapshots.
