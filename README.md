# DiCo-NLI English

Existing DeBERTa-v3 baseline for **SemEval 2027 Task 2, Track 1 (English)**:
fetch official data, train on the training split, select a checkpoint on
development data, compare independent and reversal-aware decoding, and generate
an unlabeled-test submission. No real baseline scores have been established by
the pre-training audit. See [the audit](docs/pre_training_audit.md) for findings
and [AGENTS.md](AGENTS.md) for development rules.

## Install and fetch data

Python 3.10+ is required. Python 3.12 is recommended for a new environment and
used by the CI configuration. The existing local environment was actually
Python 3.14.7; tests passed there with a PyTorch JIT compatibility warning.

On macOS/Linux, from the repository root:

```bash
make setup PYTHON=python3.12
make fetch-data
make test
make lint
make test-official
```

Without Make:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python scripts/fetch_official_assets.py --include-scorer
.venv/bin/python -m pytest
```

The fetcher downloads six public Track 1 CSVs and the unchanged official
evaluator from revision `588968e610197ddc4c440314701cbc587afc4c1b`.
`data/raw/provenance.json` and `.cache/official_dico_nli/provenance.json` record
source and SHA256 hashes. Modified cached files are rejected. Use `--force`
only when intentionally restoring/replacing assets; changing the upstream
revision also requires it. Previously unattributed files are fetched again
before a manifest is written. Data and evaluator code are ignored by Git.

Tests never download models or require a GPU. Official integration tests skip
when the separately fetched assets are absent; `make test-official` requires
them. CI fetches those assets and runs tests with model-network access disabled.
The end-to-end test trains a tiny random DeBERTa on synthetic fixtures only.

On the audited Mac, an unresolved external change repeatedly marked the editable
installation's `.pth` file as hidden. Python 3.14 skips hidden `.pth` files,
causing `ModuleNotFoundError`. If this occurs, explicitly select this checkout
for the current terminal session:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Run that from the repository root before the commands below. This also reaches
test subprocesses. Reinstalling the package alone did not prevent the flag from
returning; the source of that external change remains unverified.

## Windows PowerShell

Windows does not include GNU Make. The existing bootstrap is preserved:

```powershell
py -3.12 --version
powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap_windows.ps1
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests scripts
```

Use `-Python python` if the launcher is unavailable. `-ExecutionPolicy Bypass`
applies only to that invocation. Commands below also work through
`.\.venv\Scripts\python.exe -m dico_nli.train` (or `.predict`, `.score`,
`.experiments`). Windows execution was not tested during this audit.

## First real experiment

After setup, run:

```bash
make train-dev
```

This **trains on the 3,042 training rows**, evaluates the 660 development rows,
and selects the checkpoint with the best **independent development Weighted
F1**. It does not train on development data. Each invocation creates a unique
directory in `results/experiments/` and prints its path. Existing output
directories are rejected, including failed runs; choose a new path to retry.

The controlled baseline uses `microsoft/deberta-v3-base`, pinned to
`8ccc9b6f36199bec6961081d44eb72fb3f7353f3`, seed 42, up to 8 epochs,
patience 3, batch size 16, maximum length 128, learning rate 2e-5, AdamW weight
decay 0.01, linear warmup 0.1, and balanced class weights computed from training
labels only. Deterministic algorithms are requested where supported; warnings
are retained and equality across devices/software versions is not promised.

After reloading the selected checkpoint, the command evaluates **independent
and joint decoding of the same saved logits** using the actual official scorer.
This isolates the decoder's effect without retraining or choosing a different
checkpoint for each decoder. Compare all three metrics; no superiority is assumed.

Equivalent explicit command (omit `--output-dir` for a unique automatic path):

```bash
.venv/bin/python -m dico_nli.train \
  --train-file data/raw/train/dico_nli_train_track1_participant_labeled.csv \
  --dev-file data/raw/dev/dico_nli_dev_track1_participant_labeled.csv \
  --reference-file data/raw/dev/dico_nli_dev_track1_reference.csv \
  --model-name microsoft/deberta-v3-base \
  --model-revision 8ccc9b6f36199bec6961081d44eb72fb3f7353f3 \
  --device auto --decode independent --selection-metric weighted_f1 \
  --seed 42 --epochs 8 --patience 3 --batch-size 16 --max-length 128 \
  --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 \
  --class-weight balanced --deterministic
```

Make overrides include `DEVICE=cuda`, `DEVICE=mps`, `DEVICE=cpu`,
`RUN_DIR=results/experiments/my-new-run`, and `TRAIN_ARGS='--batch-size 8'`.
The direct training CLI retains its previous defaults (`--decode joint`,
`--selection-metric mean3`); the Make target deliberately selects the controlled
independent baseline above. Every run records the selection rule.
If no dev reference is supplied, only `--selection-metric weighted_f1` is allowed;
consistency scores are `null` (unavailable), and no official evaluation is claimed.

## Devices and Colab

`auto` chooses CUDA, then Apple MPS, then CPU. Explicit requests fail clearly
if the device is unavailable. CPU training/reloading is tested end to end;
a tiny DeBERTa forward/backward step also passed on this Mac's MPS device.
Full-size DeBERTa memory requirements and CUDA execution remain unverified.
On memory failure, reduce batch size/maximum length and retry with a new run
directory. CPU is the fallback for unsupported accelerator operations.

In a Colab GPU runtime, after placing the repository in the working directory,
use the runtime's CUDA-enabled PyTorch:

```bash
python -m pip install -e '.[dev]'
python -c "import torch; assert torch.cuda.is_available(), 'Select a GPU runtime'; print(torch.cuda.get_device_name())"
python scripts/fetch_official_assets.py --include-scorer
make train-dev VENV_PYTHON=python DEVICE=cuda
```

For local NVIDIA hardware, select a compatible CUDA wheel with the
[PyTorch installer](https://pytorch.org/get-started/locally/) before installing
this project. The dependency floor is PyTorch 2.6 because current Transformers
requires it to load the model's legacy `.bin` checkpoint. Keep `results/` on
persistent storage or copy runs off Colab before the session expires.

The fast DeBERTa tokenizer is retained from the original implementation. Its
SentencePiece conversion warns that byte fallback is unsupported, so unusual
characters can become unknown tokens. The actual cached tokenizer was checked;
tokenizer changes should be a separate documented comparison.

## Metrics and decoding

The [official evaluator](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/tree/588968e610197ddc4c440314701cbc587afc4c1b/evaluation_functions)
is authoritative. Local metrics are checked against it; completed runs retain
its full reports and fail on disagreement.

| Metric | Meaning |
| --- | --- |
| Weighted F1 | Item-level F1 weighted by gold label support across all four labels. |
| SoftCons | Fraction of gold reversible pairs whose predictions obey reversal, whether correct or not. |
| HardCons | Fraction of gold reversible pairs with both directions correct. |

Scores range from 0 to 1. `mean3` is our optional arithmetic-mean checkpoint
heuristic, **not an official fourth metric**. The gold-copy test's perfect scores
only validate the evaluator; tiny-model scores only validate software.
Neither is a real model baseline.

`EQUIVALENCE` reverses to itself; `FORWARD_ENTAILMENT` and
`BACKWARD_ENTAILMENT` swap. `NEGATIVE_OTHER` has no official reversal. Negative
gold items contribute to Weighted F1 but are excluded from SoftCons/HardCons;
predicting negative in both directions of a gold reversible pair earns neither.

Independent decoding takes each row's argmax. Joint decoding sums logits over
four assignments for an exact two-row `pair_id` group whose texts are reversals:
equivalence/equivalence, forward/backward, backward/forward, or negative/negative.
The last is a modeling assumption, not an official reversal rule. Missing IDs,
single directions, larger groups or non-reversed texts retain independent
predictions. Inference ignores labels and `reverse_pair_id` and needs no reference.

## Split integrity

Training rejects shared train/dev instance IDs or source `pair_id` values and
checks that dev reference IDs, labels and available text/pair fields match the
development input. No reference content is passed to the model or decoder.
Without source IDs, the source-level audit cannot be established and warns.

The pinned release has no shared instance/source IDs, but has **four exact
unordered phrase-pair overlaps and seven after case/whitespace normalization**
(15 dev rows across eight dev source IDs). This is a confirmed dataset limitation,
recorded in `split_audit.json`; the released split is preserved. Do not silently
filter development examples or describe the release as text-disjoint.
Near-duplicate or pretraining contamination has not been audited.

## Score predictions and produce a submission

Replace `<run-id>` with the run directory printed during training:

```bash
.venv/bin/python -m dico_nli.score \
  --reference-file data/raw/dev/dico_nli_dev_track1_reference.csv \
  --prediction-file results/experiments/<run-id>/predictions_dev_joint.csv \
  --official-cache .cache/official_dico_nli
```

Or use `make score-dev PREDICTIONS=path/to/predictions.csv`. This invokes both
local and official scoring. Evaluate both decoders before choosing a submission
strategy and record that development-based choice.

```bash
.venv/bin/python -m dico_nli.predict \
  --model-dir results/experiments/<run-id>/best_model \
  --input-file path/to/participant_unlabeled.csv \
  --output-file results/test_predictions.csv \
  --decode independent
```

Inputs need `instance_id,text1,text2`; `pair_id` is optional for joint decoding.
The output has exactly `instance_id,label`, preserving string IDs, order and row
count. Checkpoint label semantics are validated; the saved maximum length is
used unless overridden. No test labels or gold references are required.
Package/upload according to the live competition instructions; this command
does not submit anything.

## Saved results and comparisons

| Artifact in each run | Contents |
| --- | --- |
| `run_config.json` | Run ID, CLI/optimizer settings, model revision, seed, dataset/scorer hashes and origin, Git SHA/status, checkpoint path. |
| `environment.json`, `source.zip`, `working_tree.patch` | Software/Python/device, source including uncommitted code, tracked diff. |
| `split_audit.json`, `training.log`, `status.json` | Split checks, training output/errors, running/completed/failed status. |
| `metrics_history.json`, `best_metrics.json`, `best_model/` | Per-epoch selection metrics, selected epoch, model/tokenizer/config. |
| `dev_logits.npy`, `predictions_dev_{independent,joint}.csv` | Shared logits and both prediction variants. |
| `dev_metrics_{independent,joint}.json`, `official_{independent,joint}/` | Local metrics and official `scores.json`, `scores.txt`, scorer logs. |
| `comparison.json`, `predictions_dev.csv`, `dev_metrics.json` | Decoder comparison and legacy filenames for the configured selection decoder. |

```bash
make compare
.venv/bin/python -m dico_nli.experiments \
  --root results/experiments --json-output results/comparison.json
```

Comparison lists completed runs, configuration changes between successive run
directories, and tied winners for **each** metric. Different dev references/scorer
versions are grouped separately. Full configs remain in the JSON export.
Failed/incomplete runs and the old config-only attempt in
`results/deberta-v3-base/` are not reported as completed experiments. A killed
process may leave `status=running`; inspect the log and start a new run.
Back up ignored results separately; Git is not an experiment backup.

## Sources and scope

- [Official competition documentation](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI).
- [Microsoft DeBERTa-v3-base model card](https://huggingface.co/microsoft/deberta-v3-base).
- [Audit findings and verification](docs/pre_training_audit.md).

Only official English training labels are used for optimization. Public dev
labels are used for checkpoint/model selection and reporting. The pretrained
Microsoft model is an external resource to disclose in a system description.
No hidden labels, external supervised datasets, ensembles, custom losses or
tracking services were added. Do not push or publish without permission.
