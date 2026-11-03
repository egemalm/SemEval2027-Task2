# Pre-training audit — 2026-10-20

## Scope and repository state

The existing implementation, README, Makefile, package metadata, ignore rules,
fetch script and all original tests were read before editing. The training loop,
CLI entry points, four-label inventory, class weighting, early stopping and
reversal-aware objective were retained. No full pretrained-model training,
submission, push or publication was performed.

Initially the checkout was clean on `main` at
`ab2818446bf36f2fede963b1738b3a508c22b70a`. The configured remote was
`https://github.com/egemalm/SemEval2027-Task2.git`. GitHub's API confirmed that
[the original commit exists](https://github.com/egemalm/SemEval2027-Task2/commit/ab2818446bf36f2fede963b1738b3a508c22b70a).
The live remote was one commit ahead at
[`7d6727747fae13ee2d73950a8c5903174e221dba`](https://github.com/egemalm/SemEval2027-Task2/commit/7d6727747fae13ee2d73950a8c5903174e221dba),
“Add Windows PowerShell setup path.” After inspection, the clean checkout was
fast-forwarded to preserve that update. The claim that GitHub was empty was
not reproduced; the local remote-tracking ref had been stale. Audit changes
remain local and uncommitted.

The official repository's current `main` matched the existing pinned revision,
`588968e610197ddc4c440314701cbc587afc4c1b`. Its documentation, label algebra,
validation, input readers, metrics, scorer and CLI were inspected. Assets were
re-fetched from that exact revision and hashed. No official evaluator code was
edited or vendored into Git.

## Confirmed findings and corrections

Severity describes practical impact, not evidence that an expensive run failed.

| Severity | Confirmed finding | Correction or disposition |
| --- | --- | --- |
| High | Training reused a fixed output directory with `exist_ok=True`, permitting silent destruction/mixing of prior artifacts. | Fresh unique run IDs/directories by default; any existing explicit run directory is rejected. |
| Medium | CSV type inference changed `001` into `1` and numeric phrase strings into integers. | Load CSV fields as strings; preserve order/IDs through prediction and scoring. |
| Medium | Local scoring accepted self-reversing references and mismatched source IDs that the official evaluator rejects; unknown gold labels were not validated. | Validate reference IDs, pair IDs, label vocabulary and reciprocal reversal structure before scoring/training. |
| Medium | Training did not check train/dev source overlap or dev/reference label alignment. No ID overlap was found in the released data. | Block shared instance/source IDs and mismatched references before loading a model; record text overlap separately. |
| Medium | Without a reference, missing consistency scores were reported as zero and `mean3` was actually Weighted F1. | Report unavailable consistency/mean3 as null; permit only Weighted F1 selection in that mode. |
| Medium | Prediction assumed a hard-coded classifier column order, which can misinterpret other checkpoints. | Validate all four named labels and reorder logits by checkpoint semantics. |
| Medium | Inference defaulted to length 128 even after training with a different maximum length. | Save training length in checkpoint config; inference inherits it unless explicitly overridden. |
| Medium | Joint decoding coupled any two rows with a shared pair ID, without verifying reversed text. | Require exact reversed text; malformed, missing or incomplete groups fall back to independent decoding. |
| Medium | Training records lacked Git/software/hardware/data/model provenance and automatic official evaluation. | Save manifests, environment, source snapshot, logs/status, checkpoint, logits, predictions and both official reports; fail on scorer disagreement. |
| Medium | Dependency bounds allowed torch 2.4/2.5 with Transformers versions that refuse to load DeBERTa's `.bin` weights. | Raise torch floor to 2.6 and cap below 3; inspected installed Transformers' `check_torch_load_is_safe`. |
| Low | Optional inference labels could be parsed and cause failures despite being irrelevant to prediction. | Drop labels and reverse-reference metadata at the prediction input boundary. |
| Low | Loading the best checkpoint retained the training model and optimizer on-device. | Release training state before reload, reducing unnecessary peak memory. Actual prior OOM was not established. |
| Low | Cached files had no verifiable origin manifest; changing fetch revision could silently retain old files. | Hash and attribute downloaded assets, detect modifications, require explicit force for revision changes. |

During final verification the local editable-install `.pth` file had macOS's
hidden flag set. Python 3.14's `site.addpackage` explicitly skips such files,
causing import errors despite a valid source path. Clearing that file's hidden
flag restored imports temporarily; the editable package was reinstalled offline
to refresh CLI entry points. The hidden flag returned during successive tests,
including between training and prediction subprocesses. Final verification
therefore explicitly selects this checkout with `PYTHONPATH="$PWD/src"`.
No tests were skipped or weakened to bypass this environment problem. The
source of the repeated flag changes remains unresolved; see the README's
terminal-session workaround before starting training in this environment.

## What was already correct

- `make train-dev` already passed the training CSV to the optimizer and the
  development CSV to evaluation. There was no concealed train-on-dev behavior.
- Training class weights came from training labels only. References were used
  for scoring/checkpoint selection, not model features or decoder decisions.
- EQUIVALENCE and the two entailment reversal mappings were correct.
- On valid references, local Weighted F1, SoftCons and HardCons formulas matched
  the actual evaluator. Tests now cover 94 exhaustive/random synthetic
  prediction profiles plus a seeded random fixture on all 660 official dev rows.
- NEGATIVE_OTHER gold rows were excluded from consistency denominators;
  negative predictions on reversible gold pairs received no consistency credit.
- Missing pair metadata and single-direction inference already had an
  independent fallback. Joint decoding remains an optional modeling choice.
- Existing checkpoint saving/reloading, CPU selection and the four original
  tests worked. The original tests and their assertions remain in the suite.

## Confirmed dataset limitation; not silently changed

The pinned English train/dev release contains 3,042/660 rows. Train labels are
802 equivalence, 881 forward, 881 backward and 478 negative; dev has
174 equivalence, 190 forward, 190 backward and 106 negative. There are 277
reversible development pairs.

There are **zero shared instance IDs and zero shared source-pair IDs** between
splits, but four exact unordered phrase-pair overlaps. After casefolding and
collapsing whitespace, there are seven shared phrase pairs, involving 13 train
rows from seven source IDs and 15 dev rows from eight source IDs:

- `a baby` / `a small baby`
- `a black and white cow` / `a black and white horned cow`
- `are playing` / `play`
- `at the camera` / `into the camera`
- `driving` / `driving down`
- `stocks` / `us stocks`
- `suicide bomber` / `suicide bombers`

This is a **medium-severity evaluation limitation** in the public release.
Source IDs are disjoint, but the text is not fully disjoint. The code warns and
records the evidence; it does not filter/move rows or claim the official data
are text-disjoint. A future organizer clarification or separately reported
sensitivity analysis could address it. No organizer message was sent.

## Experiment records and first comparison

Every actual run gets a fresh directory, config, resolved model revision, seed,
input/scorer hashes and origin where supplied by manifests, Git SHA/status,
source snapshot, installed versions, hardware, training log, status, checkpoint,
development logits/predictions and both official score reports. Config-only,
failed and incomplete runs are excluded from comparisons. Data without an
organizer manifest are honestly recorded by path/hash rather than attributed
as official. A hard process kill can leave `status=running`.

The first real experiment is DeBERTa-v3-base on the official English training
split. Select one checkpoint by independent development Weighted F1, then
compare independent and joint decoding of exactly the same logits. The Make
target now encodes that protocol; the direct CLI's older defaults remain.
`mean3` is explicitly labeled as a local selection heuristic. No model-quality
claim follows from perfect gold-copy fixtures or tiny synthetic training.

The pre-existing `results/deberta-v3-base/` contained only `run_config.json`,
with no checkpoint, predictions or metrics. It was preserved. Its existence
is not evidence of a completed training experiment or any score.

## Verification and remaining limits

The initial suite had four passing tests and clean lint. The expanded checks
cover split/source integrity, all label mappings, negative handling, every joint
assignment, malformed references/submissions, official API and CLI integration,
94 synthetic scorer-parity profiles, actual-release parity, CPU fallback/seeds,
run preservation/failure logs, and full offline tiny-DeBERTa training/reload/
unlabeled prediction. Final command outcomes:

| Command/check | Observed result |
| --- | --- |
| `PYTHONPATH="$PWD/src" make test` | 55 passed; one Python-3.14/PyTorch JIT warning; 20.03 seconds. |
| `PYTHONPATH="$PWD/src" make test-official` | 55 passed, no skipped integration tests; same warning; 17.90 seconds. |
| `make lint` | All checks passed. |
| `make fetch-data` | All pinned files verified against their manifests. |
| `.venv/bin/python -m pip check` | No broken requirements. |
| `git diff --check` | Clean. |
| Git ignore probes | Virtualenv, data, results, cache, weights and credential paths ignored. |

Intermediate final-check attempts failed because of the `.pth` hidden-flag
problem, not a scorer or model failure; this limitation is retained above.

A separate tiny DeBERTa forward/backward check passed on **CPU and Apple MPS**,
with finite loss. The cached real DeBERTa-v3-base configuration and tokenizer
loaded at model revision `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`.
No new model weights were downloaded for this audit.

Environment inspected: Python 3.14.7, torch 2.14.1, transformers 4.57.6,
NumPy 2.5.4, pandas 2.3.3, scikit-learn 1.9.1. `pip check` found no broken
requirements. The PyTorch Python-3.14 JIT warning remains; Python 3.12 is the
recommended new environment. The fast SentencePiece conversion also warns about
unsupported byte fallback; no tokenizer policy was changed during the audit.

Unverified or intentionally deferred:

- Full pretrained DeBERTa-v3-base fine-tuning, throughput, memory and model quality.
- CUDA execution, Colab session setup, Windows bootstrap execution, and hosted
  GitHub Actions (workflow added locally; not pushed or run on GitHub).
- Dependency combinations other than the inspected environment; version ranges
  are compatibility bounds, not a universal lock. Each run saves installed versions.
- Bitwise reproducibility across devices/software, near-duplicate overlap,
  pretraining contamination, and any real superiority of joint decoding.
- The source-level separation guarantee for arbitrary custom files without pair IDs;
  those inputs receive a warning rather than a fabricated assurance.

The repository is ready for a **first controlled real run**, subject to the
reported data limitation, the local import workaround and available accelerator
memory. After setup, use `PYTHONPATH="$PWD/src" make train-dev` in this checkout;
use `make train-dev DEVICE=cuda` on an equipped GPU machine with a working install.

## Changed files

Modified: README.md, Makefile, pyproject.toml, .gitignore,
scripts/fetch_official_assets.py, src/dico_nli/{data,train,predict,decode,metrics,score}.py,
and tests/test_decode.py.

Created: AGENTS.md, src/dico_nli/experiments.py, tests/conftest.py,
tests/test_data.py, tests/test_official.py, tests/test_training.py,
.github/workflows/tests.yml, and this audit document.

The Windows bootstrap was obtained from the existing remote commit and retained.
Downloaded data/scorer manifests and local audit evidence live in ignored
`data/raw/`, `.cache/official_dico_nli/`, and `results/audit-2026-10-20/`.

## Sources

- [Official task and evaluation documentation](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/tree/588968e610197ddc4c440314701cbc587afc4c1b).
- [Microsoft model card](https://huggingface.co/microsoft/deberta-v3-base).
- [PyTorch installation guidance](https://pytorch.org/get-started/locally/).
