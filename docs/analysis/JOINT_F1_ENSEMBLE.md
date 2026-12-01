# Joint F1 selection and archived ensemble evaluation

This log records the follow-up to the two seed-42 English Track 1 runs in
[the comparison](UNWEIGHTED_COMPARISON.md). The objective is better public
development Weighted F1 with small changes to the existing pipeline. No new
GPU training result has been supplied for the joint-selection experiment.

## Starting evidence and reasoning

The best archived single model is unweighted training with joint decoding. It
scores 0.8497828304439343 Weighted F1, 0.9061371841155235 SoftCons, and
0.8592057761732852 HardCons on the 660 public development rows. It answers
558 rows correctly. Its training run selected epoch 4 using independent
Weighted F1, although its best observed prediction strategy is joint decoding.
The existing trainer already supports `--decode joint --selection-metric
weighted_f1`, so the next single-model experiment needs a command change rather
than a new training method. That run should keep the model, seed, data and all
other training settings from the unweighted baseline. Its outcome is unknown
until the GPU experiment completes.

Of the best archived model's 102 errors, 76 cross the NEGATIVE_OTHER boundary,
22 confuse equivalence and entailment, and four directly swap entailment
direction. Additional reversal rules therefore target few observed mistakes.
The balanced and unweighted runs also make different errors. This motivated a
simple equal average of their four raw logits before existing joint decoding.
No weights, thresholds or per-example corrections were fitted.

## Archived ensemble result

The two archived `dev_logits.npy` arrays each contain 660 rows and four logits
per row. Their individual independent and joint predictions reproduce the
saved files. Both prediction ID sequences match the pinned public development
file. Averaging the arrays equally and passing the result through the existing
joint decoder produces 660 predictions in the original ID order. The unchanged
organizer evaluator reports:

| Prediction recipe | Weighted F1 | SoftCons | HardCons | Correct rows |
| --- | ---: | ---: | ---: | ---: |
| Unweighted single model, joint | 84.9783% | 90.6137% | 85.9206% | 558 / 660 |
| Equal-logit archived ensemble, joint | 85.4247% | 90.6137% | 86.6426% | 561 / 660 |

The observed gain over the best archived single model is about 0.45 Weighted
F1 points and three correct rows. This is one public development set already
used for checkpoint and recipe selection. It does not establish a reliable
hidden-test gain. The two checkpoint weights were absent from the shared run
archives. Their saved development logits can reproduce this development score,
but generating ensemble predictions for new inputs requires both `best_model`
directories from the owner's Drive.

The downloaded `predictions.csv` was checked against the saved equal-logit
ensemble. It has the required `instance_id,label` columns, 660 unique IDs in
the public development order, and exactly the same 660 labels. Scoring that
download with the organizer evaluator reproduced the numbers above. A local
ZIP called `track1_dev_submission.zip` contains that file under the root name
`track1_predictions.csv`. Its contents are public development predictions.

## Implementation and Colab workflow

`colab_joint_f1.ipynb` has setup, a joint-F1 training experiment, and a
separate cell for evaluating the archived ensemble on public development data.
The training cell uses the prior unweighted settings with `--decode joint
--selection-metric weighted_f1`. Both decoders are still scored at the end of
training on the selected checkpoint. The ensemble cell reads the two tracked
logit arrays, validates development IDs and logit shapes, applies the existing
decoder, writes a fresh prediction file to Drive, and invokes the organizer
scorer. It does not require checkpoint weights. Setup accepts a local source
archive, an existing checkout, or a fresh clone of this repository. The final
cell adds the extracted source directory to the running notebook's import path
because a package installed by a subprocess was not immediately importable in
the active notebook process.

Prediction CLI now accepts optional `--second-model-dir` for equal-logit
averaging when both real checkpoints are available. Each model uses its own
tokenizer and saved sequence length, then the existing decoder handles the
averaged logits. The original one-checkpoint command remains usable. Trainer
startup also accepts either string hashes or `{"sha256": ...}` records in the
official scorer provenance manifest, after a CPU run exposed the older string
form in the local cache. The cached scorer files were independently checked
against that manifest.

The local verification completed 33 CPU tests, Ruff lint and Git whitespace
checks. A tiny local two-checkpoint inference run exercised the new CLI path.
The archived ensemble cell was executed locally and its official Weighted F1,
SoftCons and HardCons matched the downloaded prediction file. No serious GPU
training run was performed locally, and no new model checkpoint is represented
by this analysis.
