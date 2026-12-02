# Project handoff

## English Track 1 results

The Qwen ensemble has since reached **87.1451% verified development Weighted F1**. Seed 13 with plain bidirectional decoding scored **87.21%** in the Colab log. [Replication log and submission choice](analysis/QWEN_LORA_REPLICATION.md) · [Writer’s companion briefing](report/FOLLOW_UP.md)

The earlier December 2 blend scored **85.4918% Weighted F1**.
The November 30 ensemble averages the raw logits of the balanced and unweighted seed-42
DeBERTa-v3-base checkpoints, then applies joint decoding. On the same 660 rows
it gets three more answers right than the archived unweighted checkpoint, improves
HardCons by 0.7220 percentage points and ties SoftCons. The contributor's
report records an official rescore of the downloaded predictions. A subsequent joint export scored
85.2904% F1, 92.7798% SoftCons and 88.4477% HardCons. The team retained the
ensemble for its higher F1. The export lacks the run metadata needed to identify
its checkpoint.
[Ensemble evidence](analysis/JOINT_F1_ENSEMBLE.md) · [Public-dev notebook](../colab_joint_f1.ipynb)

| Public development recipe | Weighted F1 | SoftCons | HardCons | Correct / 660 |
| --- | ---: | ---: | ---: | ---: |
| Balanced, independent | 84.5184% | 88.8087% | 85.1986% | 556 |
| Balanced, joint | 83.8441% | 90.6137% | 85.9206% | 551 |
| Unweighted, independent | 84.2641% | 88.0866% | 83.7545% | 553 |
| Unweighted, joint (reported Codabench submission 1076773) | 84.9783% | 90.6137% | 85.9206% | 558 |
| Equal mean logits, joint | 85.4247% | 90.6137% | 86.6426% | 561 |
| Subsequent joint export | 85.2904% | **92.7798%** | **88.4477%** | 562 |
| Frozen NLI classifier + archived ensemble, joint | **85.4918%** | 91.3357% | 87.0036% | 562 |

### December 2 development submission

Upload the local file
`results/submissions/20261202T202742Z-e3992aba/track1_dev_submission.zip`
to the English Track 1 **development** phase. Its single root entry,
`track1_predictions.csv`, has the exact `instance_id,label` header and all
660 public-dev IDs in participant order. The CSV extracted from this ZIP was
rescored with the pinned organizer evaluator. Its SHA-256 is
`520381129fa7b80bea56fc6271637d87b0e0ff58ad2aeb362bb81e9251efffea`.
The local score is ready to report as a development result. A CodaBench receipt
and hidden-test score are pending.

| Recipe on the same 660 rows | Independent Weighted F1 | Joint Weighted F1 |
| --- | ---: | ---: |
| Archived ensemble | 85.4035% | 85.4247% |
| Frozen NLI classifier | 80.1939% | 80.6037% |
| Fixed blend | 85.2085% | **85.4918%** |

The logistic regression was fit once on the 3,042 official training rows. Its
inputs are the frozen NLI encoder’s outputs for both phrase orders, phrase lengths
and word overlap. The encoder revision is `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7`.
The blend averages its four class scores with the archived ensemble’s four logits,
giving the frozen classifier 50% weight and each archived model 25%. Public-dev
Weighted F1 selected the recipe and decoder. The joint blend fixed six of the
archived ensemble’s errors and introduced five, a gain of 0.0670 percentage points.
The 0.90 target remains unmet. [Encoder model card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli)

Submitting the prepared ZIP requires no Colab run. Run the single cell to
reproduce the comparison or generate predictions for a new unlabeled English
participant file. The measured CPU run took 198.5 seconds with the encoder
already cached. For new IDs, reproducing the blend requires both original
Drive checkpoints listed below. If either is missing, the notebook reports
that it used the standalone classifier. [Single-cell notebook](../notebooks/track1_fast_f1.ipynb)

The subsequent binary-classifier and selective-switching experiments retained the
December 2 submission. [Held-out results and decision](analysis/SELECTIVE_OTHER.md)

### What the frozen folds tell us

The grouped study asks how consistently a recipe helps on new phrase pairs.
Each fold fits on 1,278–1,322 official training rows, selects a checkpoint on
separate inner rows and predicts its outer assessment once. Together the outer
folds cover 2,430 rows. An additional 612 rows are reserved for confirmation.
The public-dev rows above were used for checkpoint selection by the full-training
runs. Compare recipes within a table. [Protocol and verification](analysis/GROUPED_SEED42_REVIEW.md)

| Pooled outer-fold recipe, seed 42, joint decoding | Weighted F1 | SoftCons | HardCons |
| --- | ---: | ---: | ---: |
| Unweighted base | 80.678% | 91.292% | 83.562% |
| Balanced base | 80.548% | 91.585% | 83.855% |
| NLI initialization | 80.322% | 90.900% | 83.562% |
| Equal mean logits | 80.886% | 91.487% | 83.953% |
| Equal mean probabilities | 80.715% | 91.585% | 83.757% |
| Unweighted base with 0.05 smoothing | 80.676% | 89.824% | 83.366% |

The first three grouped suites were verified from exported artifacts. The
ensemble and smoothing figures come from the reported Colab comparisons.
Equal mean logits gained 0.208 pooled F1 points. The paired changes on folds
0, 1 and 2 were +1.380, −0.150 and −0.675 points, with a pooled conditional
95% interval of [−0.660, +1.089]. The unweighted checkpoint remains the cheaper
research control. The December 2 blend has only been assessed on public development.

The baseline made 317 of its 475 errors at the NEGATIVE_OTHER boundary.
Smoothing lowered precision for that class and lost 1.468 SoftCons points.
We tried DeBERTa-v3-large on the same folds to target those errors. The suite
did not finish within the two-hour Colab session. We closed the large-encoder
trial on compute and operational cost grounds. Its comparative accuracy remains
unknown. [Detailed trial log](analysis/GROUPED_SEED42_REVIEW.md#deberta-v3-large-trial-closed-at-the-colab-session-limit)

### Reusing the predictions

The archived ensemble notebook can regenerate predictions for the public dev
IDs from tracked logits. For new inputs, pass the unweighted and balanced
checkpoint directories to `dico-predict --model-dir ... --second-model-dir ...`.
Add `--logits-file ...` to save the same averaged logits used for decoding.
For a Track 1 prediction submission, place `track1_predictions.csv` at the ZIP
root with exactly the columns `instance_id,label` and the IDs for that phase.

The user ran both experiments in Colab on a Tesla T4. Their uploaded predictions
were independently checked against the official scorer, and saved logits
reproduce both decoding modes. The checkpoint weights were not uploaded for
analysis; GPU inference itself was not independently repeated locally.

## What has been built

- Pinned official English train/dev assets and official evaluator download.
- Four-label DeBERTa-v3 sequence-classifier fine-tuning, early stopping and
  checkpoint selection on independent development Weighted F1 for these runs.
- Independent and joint decoding from the same selected checkpoint's logits.
- Prediction without gold labels, gold references or reverse-pair metadata.
- Strict prediction IDs/format, split-overlap checks, official scorer parity.
- Unique run folders with config, provenance, source hashes/snapshot, logs,
  checkpoints, predictions, scores, hardware and software information.
- File-based experiment comparison, CPU tests, CI definition, Windows and WSL
  setup guidance, and repository-specific [AGENTS.md](../AGENTS.md).
- A fix for the `_Tee.close` shutdown exception, with regression tests. A retained
  third-party logger can now close/flush its stream after the training log ends
  without closing the console or accessing the closed file. The old error occurred
  after saved results; it did not invalidate the two runs documented here.

## Completed experiments

| Setting | Run ID | Selected epoch | Epochs actually run |
| --- | --- | ---: | ---: |
| Balanced | `20261103T232335Z-d1105fd8` | 7 | 8 |
| Unweighted | `20261104T000315Z-7162c5fd` | 4 | 7 (early stopped) |

Both use `microsoft/deberta-v3-base`, model revision
`8ccc9b6f36199bec6961081d44eb72fb3f7353f3`, seed 42, batch size 8, max length
128, learning rate 2e-5, weight decay 0.01, warmup 0.1, maximum epochs 8,
patience 3, and independent Weighted F1 for checkpoint selection. Only class
weighting was changed. Joint scores are computed afterwards on each run's same
selected checkpoint; a separate joint-optimized checkpoint was not selected.
Use the explicit settings above for reproduction: the historical CLI/Makefile
defaults remain unchanged and do not themselves describe these Colab runs.

The original metadata records base Git commit `7d67277` plus uncommitted audit
changes. Their ten training source-module hashes match published audit commit
`b5a84b5`; the source-hash dictionaries are identical between the two runs.
The newer logger fix does not change either saved model or archived predictions.

## Main findings

- The main weakness is NEGATIVE_OTHER versus the three inference relations, not
  simply swapping forward and backward labels. The unweighted joint baseline has 102
  individual errors: 76 cross the negative/other boundary, 22 confuse equivalence
  with entailment, and four directly swap entailment direction.
- Comparing joint decoders, genuine NEGATIVE_OTHER items correct rose from 75 to
  82 of 106. Valid inference rows incorrectly rejected as other stayed at 52.
  The original hypothesis that removing balancing would reduce those rejections
  was not supported by this seed; the gain came from better true-other recall.
- The same HardCons score hides turnover: nine pairs were fixed and nine damaged
  between the joint models. Do not claim the new model simply retains all old
  correct answers and adds new ones.
- Raw softmax scores are overconfident: 84 wrong unweighted independent answers
  have a score of at least 99%. Those scores are not calibrated correctness odds.
- The official data has four exact unordered text pairs repeated under different
  source IDs across train/dev (seven dev rows). Source IDs do not overlap. Keep
  the official split and report this known lexical overlap.
- Pair-group bootstrap intervals for the observed F1 gains span zero. They do
  not account for training-seed variance or checkpoint/model selection on dev.

Read the [historical baseline analysis](analysis/BASELINE.md) and the
[verified comparison](analysis/UNWEIGHTED_COMPARISON.md) for examples, counts,
training history, limitations and copy-paste Colab commands.

## Start locally and reproduce the analyses

Use Python 3.10+; 3.12 is the locally tested environment. From the repo root:

```bash
make PYTHON=python3.12 setup
make fetch-data
make test
make lint
make analyze-saved
```

On Ubuntu/WSL use an available supported interpreter, e.g. `make PYTHON=python3
setup`. See the main [README](../README.md) for Windows PowerShell and setup
without Make.

The final command reads the [checked-in evidence](experiments/README.md), verifies
data/scorer hashes, saved logits and original scores, then writes fresh error
CSVs, pair summaries and comparison statistics under ignored
`results/analyses/<analysis-id>/`. It requires no GPU, model weights or private
Drive access. Keep these regenerated files outside Git.

## Earlier replication proposal, not yet run

The original public-dev replication below remains a historical controlled
comparison, but public dev is already used for selection. Prefer the new
[Colab grouped protocol](COLAB_RESEARCH.md) for prospective model decisions.

Repeat **both** balanced and unweighted training with seed 43, keeping the above
settings and independent-F1 checkpoint selection fixed. Both decoders are
evaluated automatically. If the comparison remains useful, finish matched seed
44 runs and report averages/variation rather than only the best seed. The full
two-run Colab cell is in the [comparison report](analysis/UNWEIGHTED_COMPARISON.md#recommended-next-step-matched-seed-43-replication).

Use a CUDA runtime and confirm `torch.cuda.is_available()` before training.
Use `/content/SemEval2027-Task2` for code/data and a persistent output directory
such as `/content/drive/MyDrive/DiCoNLI/experiments`. A new clone now contains all
source changes; the earlier source ZIP overlay is no longer necessary.

## Checkpoints and deliberately external files

The full original run folders live in the owner's Google Drive:

```text
MyDrive/DiCoNLI/experiments/20261103T232335Z-d1105fd8/
MyDrive/DiCoNLI/experiments/20261104T000315Z-7162c5fd/
```

`best_model/` in each folder is needed to make fresh predictions with that
already-trained model. These weights were not present in either uploaded ZIP
or the local workspace and therefore cannot be published by this handoff.
The owner must share/copy them separately if a collaborator needs inference
from those exact checkpoints. Training new experiments does not require them.
No public checkpoint URL is available; these are owner-relative Drive paths.

Small evidence snapshots include configuration, history, logits, predictions,
compressed logs and official scores. They omit `software_versions.json`,
`status.json` and `source_snapshot/` because those files were not supplied in
the uploads; do not fabricate replacements. The full Drive folders should
contain the normal runtime artifacts.

Downloaded input data/scorer code, virtual environments, caches, credentials,
trained weights and generated analyses stay outside Git. Official input data
and scorer code are reproducibly fetched at the recorded organizer revision.
The current trainer saves a selected model checkpoint; optimizer-state resume
of an interrupted training run is not implemented.
