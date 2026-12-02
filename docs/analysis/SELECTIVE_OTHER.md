# When should a second model decide NEGATIVE_OTHER?

On December 2, 2026 we tested whether a second classifier could improve the
decision between a genuine inference relation and `NEGATIVE_OTHER`. In the
public-dev blend, that distinction accounted for 74 of its 98 errors. The
experiments below use frozen partitions of official English training data.
The reference in each comparison is the seed-42 unweighted DeBERTa-v3-base
checkpoint for that fold. The public-dev submission scores 0.854918 on a
different set of rows. [Submission handoff](../HANDOFF.md#december-2-development-submission)
· [Frozen partition protocol](GROUPED_SEED42_REVIEW.md)

## Replacing the binary decision on every row

Both experiments kept the baseline's choice among equivalence, forward
entailment and backward entailment whenever the binary classifier predicted
a genuine relation. The organizer's evaluator scored both decoders on the
same 816 fold-0 assessment rows.

| Binary decision | Independent Weighted F1 | Joint Weighted F1 | Joint SoftCons | Joint HardCons | Rows fixed / damaged vs baseline, joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.777770 | 0.778627 | 0.912791 | 0.799419 | — |
| Qwen3-8B few-shot | 0.724283 | 0.723025 | 0.857558 | 0.726744 | 36 / 85 |
| Supervised logistic regression | 0.754968 | 0.754873 | 0.898256 | 0.781977 | 38 / 58 |

The Qwen run (`20261202T205057Z-f3781b98`) used the Unsloth Q3_K_S GGUF
at revision `a6adef130ffb23ddaf1a62fec9dced968c9bc482`. Six demonstrations
came from the fold's fit partition. Each distinct unordered text pair received
one yes/no decision from next-token logits with thinking disabled. The judge
recovered 28 genuine relations and rejected 66 that the baseline recognized.
[Judge script](../../scripts/evaluate_binary_judge.py)

The supervised run (`20261202T210008Z-7349f86e`) fit a standardized logistic
regression (C = 0.01) to the 1,287 fit rows. Features came from the frozen
bidirectional NLI encoder and word overlap used in the December 2 notebook,
with phrases in canonical text order. On 327 inner-selection rows, joint
four-class Weighted F1 selected a 0.60 positive-class threshold. On outer
assessment, the classifier recovered 32 genuine relations and lost 42.
Both replacement policies stopped after fold 0.

## Switching only on disagreement

Run `20261202T210503Z-5607bc90` retained the unweighted baseline's choice
among the three inference labels. A switch was eligible only if the two
models disagreed about `NEGATIVE_OTHER`. Confidence was the absolute difference
between the baseline's softmax probability for other and its largest probability
among the three inference labels. Joint decoding used the larger gap across
verified reversed rows, so the switch applied to both directions together.

Each fold's inner split selected one cutoff by joint four-class Weighted F1.
The options, in tie-breaking order, were never switch, 0.25, 0.50, 0.75 and
1.00. A gap at or below the cutoff allowed the switch. We froze the cutoff
before applying it to that fold's outer rows. These inner splits had also
served for checkpoint selection. Every archived prediction file was reproduced
from the saved logits and checked for ID order. The supervised probe's missing
inner probabilities were regenerated on CPU from its saved classifier and
frozen encoder. Its original 0.60 binary threshold was retained.

| Second model | Fold | Selected cutoff | Baseline joint F1 | Selective joint F1 | Rows fixed / damaged |
| --- | ---: | --- | ---: | ---: | ---: |
| Supervised probe | 0 | Never switch | 0.778627 | 0.778627 | 0 / 0 |
| Balanced DeBERTa | 0 | 1.00 | 0.778627 | 0.784315 | 12 / 8 |
| Balanced DeBERTa | 1 | 0.50 | 0.825777 | 0.823418 | 2 / 4 |
| Balanced DeBERTa | 2 | Never switch | 0.815686 | 0.815686 | 0 / 0 |

Across 2,430 outer rows, official pooled joint Weighted F1 moved from **0.806782
to 0.808007** with selective use of the balanced model. It fixed 14 rows and
damaged 12. Pooled independent Weighted F1 moved from 0.805427 to 0.805876.
Joint SoftCons fell from 0.912916 to 0.909980. The grouped comparison command
confirmed matching partition hashes and seed. The archived equal-logit ensemble
had already reported 0.80886 pooled joint F1 on these folds.

**Decision.** Keep the existing 0.854918 public-dev submission. The supervised
probe provided no fold-0 gain under the selected policy. The balanced model's
small pooled gain came from one fold and cost consistency. This single-seed
study gives insufficient evidence to spend another submission on the rule.
Public dev and the reserved confirmation split were left out of this screen.

The ignored `results/experiments/<run-id>/` directories contain the exact worker
under `source_snapshot/`, configuration, input hashes, predictions, and official
scores. For the selective run, `comparison.csv` contains both decoders per fold,
`assessment_summary.json` contains the balanced model's pooled results, and
each `selection.json` records the inner F1 at every candidate cutoff.
