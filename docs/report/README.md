# SemEval 2027 Task 2, Track 1 — report briefing

Evidence through December 2, 2026. Joint decoding improved paired correctness more consistently than it improved item-level Weighted F1. On the grouped outer folds, it completed 26 additional reversible pairs for the unweighted model, increasing HardCons by 2.54 percentage points and Weighted F1 by 0.14 points. The subsequent Qwen replication and latest development scores are documented in the [companion briefing](FOLLOW_UP.md). The unweighted single checkpoint remains the research reference. Final evaluation scores and placement are pending.

## Task and data

DiCo-NLI tests directional consistency in fine-grained natural language inference. Track 1 is monolingual English. The input is an ordered phrase pair from the organizer’s PhrasIS-derived release. Equivalence survives swapping, and forward entailment becomes backward entailment. For example, “a red bicycle” entails “a bicycle,” so swapping the phrases changes the label from `FORWARD_ENTAILMENT` to `BACKWARD_ENTAILMENT`. `NEGATIVE_OTHER` combines relations outside the three reversible classes. PhrasIS draws its phrases from captions and news headlines. The organizer prohibits using the original PhrasIS dataset for system development. [Task and rules](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/) · [PhrasIS paper](https://doi.org/10.1093/jigpal/jzae037)

| Official split | Ordered rows | Source IDs | Reversible pairs | Equivalence | Forward | Backward | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 3,042 | 1,760 | 1,282 | 802 | 881 | 881 | 478 |
| Public development | 660 | 383 | 277 | 174 | 190 | 190 | 106 |

Train and dev have disjoint instance and source-pair IDs. Four exact unordered text pairs recur under different source IDs across the splits and affect seven dev rows. The project preserved the official split. [Data audit](../PRETRAINING_AUDIT.md)

| Official metric | Definition |
| --- | --- |
| Weighted F1 | Item-level F1 across all four labels, weighted by gold class support. |
| SoftCons | Fraction of reversible gold pairs whose predicted labels obey the reversal mapping, regardless of correctness. |
| HardCons | Fraction of reversible gold pairs for which both predictions match gold. |

Gold other-class rows count toward Weighted F1 and are excluded from both consistency denominators. Other/other predictions on a reversible gold pair earn zero on both consistency measures. The organizer reports the three scores separately. The repository's `mean3` is a local checkpoint-selection option. [Official evaluation](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/evaluation_functions/)

## System

Fine-tune the open-weight Microsoft DeBERTa-v3-base encoder with a four-label classification head. Tokenize the two texts as an ordered pair, padding and truncating to 128 tokens. The balanced loss weights class c by N/(4n_c), using counts from the fit split. The unweighted recipe uses ordinary cross-entropy. Both archived runs trained on all 3,042 official train rows with seed 42, batch size 8, AdamW, learning rate 2e-5, weight decay 0.01, linear scheduling with 10% warmup, gradient clipping at 1.0, a limit of eight epochs, and early-stopping patience three. The Colab runs used a Tesla T4 and selected the first maximum of independent dev Weighted F1. Balanced training selected epoch 7 of 8. Unweighted training selected epoch 4 and stopped after epoch 7. [Training code](../../src/dico_nli/train.py) · [Archived runs](../experiments/README.md) · [DeBERTaV3 paper](https://openreview.net/forum?id=sE7-XhLxHA)

Independent decoding takes each row's argmax. Joint decoding uses the same logits. When exactly two rows share a public `pair_id` and their texts and language fields swap, choose the assignment with the largest sum of the two corresponding logits from (E,E), (F,B), (B,F), and (N,N). Here N denotes `NEGATIVE_OTHER`. Allowing (N,N) is a modeling choice. Unmatched rows fall back to independent decoding. The model takes the two texts as input. Gold labels and `reverse_pair_id` are used only for evaluation. The output preserves IDs and row counts in `instance_id,label` format. [Decoder](../../src/dico_nli/decode.py) · [Prediction CLI](../../src/dico_nli/predict.py)

The equal-logit ensemble averages the balanced and unweighted checkpoints' raw logits with fixed weights of 0.5 before joint decoding. No ensemble weights or thresholds were fitted. The grouped comparison also averaged softmax probabilities and summed their logs for joint decoding. [Ensemble analysis](../analysis/JOINT_F1_ENSEMBLE.md)

## Public-development results

The unmodified organizer evaluator scored all six recipes on the same 660 public development rows.

| Recipe | Weighted F1 | SoftCons | HardCons | Correct / 660 |
| --- | ---: | ---: | ---: | ---: |
| Balanced, independent | 84.5184% | 88.8087% | 85.1986% | 556 |
| Balanced, joint | 83.8441% | 90.6137% | 85.9206% | 551 |
| Unweighted, independent | 84.2641% | 88.0866% | 83.7545% | 553 |
| Unweighted, joint | 84.9783% | 90.6137% | 85.9206% | 558 |
| Equal mean logits, joint | 85.4247% | 90.6137% | 86.6426% | 561 |
| Frozen NLI classifier + equal mean logits, joint | **85.4918%** | 91.3357% | 87.0036% | 562 |

Joint decoding improved both consistency metrics on both checkpoints. Weighted F1 fell by 0.67 points for the balanced checkpoint and rose by 0.71 points for the unweighted one. The ensemble gained 0.45 F1 points and 0.72 HardCons points over the best single checkpoint, fixing 15 wrong rows and losing 12 correct rows. Both recipes had 251 soft-consistent pairs. Fully correct pairs rose from 238 to 240 out of 277. The dev set was used to select the full-training checkpoints. [Archived metrics](../experiments/metrics.csv) · [Ensemble notebook](../../colab_joint_f1.ipynb)

A subsequent public-dev prediction export scored 85.2904% F1, 92.7798% SoftCons and 88.4477% HardCons. It improved both consistency scores and the team retained the ensemble for its higher F1. Attribution to a specific initialization requires the corresponding run configuration. [Export analysis](../analysis/JOINT_F1_ENSEMBLE.md#nli-initialization-follow-up)

The December 2 blend fixed six archived-ensemble errors and introduced five on the public split used for recipe selection. The organizer scorer verified the prepared ZIP locally. [December 2 submission handoff](../HANDOFF.md#december-2-development-submission)

The handoff records CodaBench development submission `1076773` for the unweighted joint model. Its scores are reproducible locally. The public CodaBench page did not provide a usable submission or leaderboard record during verification. The documented ensemble ZIP contains public-development predictions. [Handoff](../HANDOFF.md) · [CodaBench](https://www.codabench.org/competitions/18038/)

## Grouped experiment and ablations

Three frozen outer folds were constructed inside the official training split. Source IDs, normalized unordered duplicates, and lexical near matches form connected groups. Each fit used 1,278–1,322 rows, selected its checkpoint by independent Weighted F1 on 309–337 inner rows, and predicted 799–816 outer rows. Pooled scores use the concatenated 2,430 outer predictions covering 1,022 reversible pairs. A further 612 rows were reserved from all grouped fits, selections, and assessments. Earlier full-training checkpoints used those rows. Compare recipes within each evaluation protocol because the grouped and public-dev experiments use different fit sizes and assessment sets. [Grouped protocol](../analysis/GROUPED_SEED42_REVIEW.md)

| Seed-42 recipe | Decoder | Weighted F1 | SoftCons | HardCons |
| --- | --- | ---: | ---: | ---: |
| Unweighted base | Independent | 80.543% | 86.791% | 81.018% |
| Unweighted base | Joint | 80.678% | 91.292% | 83.562% |
| Balanced base | Joint | 80.548% | 91.585% | 83.855% |
| NLI-initialized base | Joint | 80.322% | 90.900% | 83.562% |
| Equal mean logits | Joint | 80.886% | 91.487% | 83.953% |
| Equal mean probabilities | Joint | 80.715% | 91.585% | 83.757% |
| Unweighted base with 0.05 label smoothing | Joint | 80.676% | 89.824% | 83.366% |

The three unsmoothed single-model suites were independently verified from exported logits and predictions. The grouped ensemble and smoothing figures come from reported Colab outputs. The NLI ablation retained the encoder and pooler from a model trained on MultiNLI, FEVER-NLI, and ANLI and initialized a fresh task head. The original base recipes used no additional task fine-tuning data. Pretraining overlap is unknown. [Grouped evidence](../analysis/GROUPED_SEED42_REVIEW.md) · [NLI model card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli)

The equal-logit ensemble gained 0.208 pooled F1 points over unweighted joint, with fold deltas of +1.380, −0.150, and −0.675 points. The 95% paired-bootstrap interval was [−0.660, +1.089] points. Resampling retained source and duplicate components within each fold and conditions on the fitted seed-42 checkpoints. Seed-to-seed variation remains unmeasured. Balancing traded 0.13 F1 points for three additional fully correct pairs. NLI initialization lowered pooled F1 by 0.36 points. Smoothing left F1 essentially flat and lowered SoftCons by 1.47 points. The DeBERTa-v3-large three-fold comparison exceeded the two-hour Colab session. We retired that approach because the cost of a complete comparison and subsequent replication exceeded the project budget. Its pooled scores remain unknown. [Grouped review](../analysis/GROUPED_SEED42_REVIEW.md) · [Joint-F1 experiment](../analysis/JOINT_F1_ENSEMBLE.md)

## Error analysis

- The unweighted joint model made 76 of 102 public-dev errors and 317 of 475 outer-fold errors at the other-class boundary. On the outer folds, it rejected 178 valid inference rows as other, missed 139 genuine other rows, and directly swapped entailment direction on 10 rows. [Public-dev analysis](../analysis/UNWEIGHTED_COMPARISON.md) · [Grouped analysis](../analysis/GROUPED_SEED42_REVIEW.md)
- The November 30 ensemble's class F1 was 85.21% for equivalence, 90.81% for forward entailment, 90.08% for backward entailment, and 67.78% for other. Of 99 errors, 77 crossed the other-class boundary. The ensemble correctly recognized 81 genuine other items, compared with 82 for unweighted joint. [Ensemble reproduction](../../colab_joint_f1.ipynb)
- Of the 39 reversible public-dev pairs that failed HardCons for unweighted joint, 26 received other/other and 13 received a wrong but reversal-compatible inference relation. A paired example and a four-way confusion matrix can illustrate why consistency and correctness need separate metrics. [Error examples](../analysis/UNWEIGHTED_COMPARISON.md)

## Paper structure and reproducibility

1. **Introduction and task.** Explain ordered phrase inference and ask whether using both directions improves paired correctness and item-level F1.
2. **System.** Describe the actual submitted recipe, fine-tuning settings, four-assignment decoding rule, and independent fallback. The organizer's LREC pilot motivated the backbone choice and used a different evaluation protocol. [LREC pilot](https://aclanthology.org/2026.lrec-1.423/)
3. **Experiments.** Report public development, grouped assessment, and final evaluation separately. The strongest ablation uses the same checkpoint for both decoders.
4. **Analysis and limitations.** Discuss other-class errors, mixed ensemble results, dev-based checkpoint selection, lexical overlap, the single-seed evidence, and the unscored grouped reservation.
5. **Final submission.** Fill in the confirmed team name, author affiliations, selected recipe, submission ID, and final test metrics. The standing title pattern is `[Team Name] at SemEval-2027 Task 2: Reversal-Aware Decoding for English Phrase Inference`. The published single-task review limit is five pages excluding references, acknowledgments, and appendices. Use the host conference style files. The preliminary schedule lists evaluation January 10–31, 2027 and paper submission in February 2027. The task-paper citation is still a placeholder. [Paper requirements](https://semeval.github.io/paper-requirements.html) · [System paper guide](https://semeval.github.io/system-paper-template.html) · [Task schedule](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/)

The official data and evaluator are pinned to `588968e610197ddc4c440314701cbc587afc4c1b`. The base checkpoint revision is `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`. The balanced run is `20261103T232335Z-d1105fd8` and the unweighted run is `20261104T000315Z-7162c5fd`. Use `make fetch-data` and `make analyze-saved` after setup to reproduce the single-checkpoint dev comparisons from the tracked logits and official scorer. The linked notebook reproduces the ensemble dev score. Inference on new inputs requires the externally stored checkpoint weights. The briefing was verified at repository commit `d6128a9` using archived and grouped comparisons, official rescoring, 43 passing CPU tests, and Ruff. [Evidence manifest](../experiments/manifest.json) · [Project README](../../README.md)
