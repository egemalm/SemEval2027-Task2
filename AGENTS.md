# Working on DiCo-NLI English

This is the existing SemEval 2027 Task 2 Track 1 pipeline. Inspect README.md,
Makefile, pyproject.toml, the relevant source and tests before editing. Preserve
working command-line behavior and the project structure. Prefer small,
testable changes; avoid major rewrites, unnecessary abstractions, new tracking
services, custom losses or ensembles unless requested.

## Competition correctness

- Train only on the released training split. Development labels are for
  evaluation and explicitly documented checkpoint/hyperparameter selection.
  Never use hidden evaluation labels, including for decoding or model selection.
- Keep source-pair IDs disjoint across train/dev. Reversed directions and language
  variants of a source belong to the same split. Report text overlap separately;
  do not silently filter or move organizer rows to improve a score.
- Prediction must work on unlabeled CSVs, without references or reverse_pair_id.
  Missing/incomplete pair_id groups fall back to independent predictions.
- Preserve IDs as strings, row counts, input order and submission columns
  `instance_id,label`. Check checkpoint label order before interpreting logits.
- EQUIVALENCE is self-reversing; FORWARD_ENTAILMENT and BACKWARD_ENTAILMENT swap.
  NEGATIVE_OTHER has no official reversal. Negative gold items are excluded
  from consistency metrics, but included in Weighted F1. Negative predictions
  on gold reversible pairs do not earn consistency credit.
- The pinned organizer evaluator is authoritative. Never silently modify it.
  Test local metrics against it; document any upstream revision change.
  `mean3` is a local checkpoint-selection heuristic, not an official fourth metric.

## Experiments and evidence

- Never fabricate scores or claim training/tests ran without evidence. Perfect
  gold-copy fixtures and tiny random-model smoke tests are software validation,
  not model performance or competition baselines.
- Save each actual run under a fresh directory in results/experiments/ (or an
  explicitly supplied new output directory). Never overwrite completed runs.
  Preserve config, seed, resolved model revision, dataset/scorer hashes and origin,
  code snapshot/Git SHA, environment/device, logs, checkpoint, dev predictions
  and official scores. Mark failures as failures, retain their logs.
- Compare changes with previous baselines on the same development set and scorer.
  The first comparison uses independent and joint decoding of identical logits
  from one selected checkpoint. Do not claim either is better without real results.
- Document assumptions, external model/data resources and selection criteria.
  Do not start expensive training unless the user requests it.

## Validation and repository hygiene

- Run `make test` and `make lint` before reporting completion. For changes to
  metrics/training, run `make fetch-data` then `make test-official` as well.
  Tests must run on CPU without downloading models. Official integration tests
  may use separately fetched small public CSVs/scorer assets; CI requires them.
- Keep data/raw/, .cache/, results/, models/, weights, credentials and virtual
  environments out of Git. Inspect `git status` and the diff after edits.
- Report confirmed bugs separately from risks or unverified hardware behavior.
  State exactly which checks ran and what remains unverified.
- Never push or publish changes without explicit user permission.
