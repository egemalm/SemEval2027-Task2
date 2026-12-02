# Qwen2.5-1.5B LoRA replication · December 2, 2026

Run `20261202T211719Z-4172cfc8` tested the published 0.8715 English public-dev ensemble after the held-out binary judges and selective models failed to produce a consistent gain. The question was whether direct four-label supervision, followed by bidirectional prediction on every input, could outperform the 0.854918 frozen blend. The team ran the released configuration at commit `e405f9ce5e990e5d9bce79f6ae81c525288c7fff`. The replication pinned the base model to `8faed761d45a263340a0528343f099c05c9a4323` and added per-seed adapter and classification-head saving. [Original implementation](https://github.com/jhinezeal123/DiCo-NLI/tree/e405f9ce5e990e5d9bce79f6ae81c525288c7fff) · [Replication notebook](../../notebooks/track1_qwen_lora_replication.ipynb)

The model trained for three fixed epochs on the 3,042 official English training rows with maximum length 128, batch size 8, learning rate 0.0001, weight decay 0.01, 10% warmup and label smoothing 0.1. LoRA used rank 16, alpha 32 and dropout 0.05 on attention and MLP projections. The fixed final epoch supplied all probabilities. The organizer scorer evaluated 660 public development rows. The Colab console reported sequential seed training times of 485, 445 and 465 seconds on GPU 0 (23 min 15 s total worker time). The GPU model was not supplied in the console excerpt.

| Seed or ensemble | Decoder | Weighted F1 | SoftCons | HardCons |
|---|---|---:|---:|---:|
| 42 | Standard | 0.8419 | 0.8556 | 0.8339 |
| 42 | Bidirectional | 0.8650 | 0.9422 | 0.8953 |
| 42 | Bidirectional, other ×0.8 | 0.8569 | 0.9495 | 0.9025 |
| 13 | Standard | 0.8334 | 0.8484 | 0.8195 |
| 13 | Bidirectional | **0.8721** | 0.9422 | 0.9061 |
| 13 | Bidirectional, other ×0.8 | 0.8651 | 0.9603 | 0.9134 |
| 7 | Standard | 0.8378 | 0.8845 | 0.8556 |
| 7 | Bidirectional | 0.8659 | 0.9603 | 0.9206 |
| 7 | Bidirectional, other ×0.8 | 0.8687 | 0.9711 | 0.9314 |
| 42, 13, 7 | Standard | 0.8510 | 0.8881 | 0.8592 |
| 42, 13, 7 | Bidirectional | 0.8701 | 0.9495 | 0.9061 |
| 42, 13, 7 | Bidirectional, other ×0.8 | **0.8715** | **0.9639** | **0.9170** |

Standard decoding uses the input order. Bidirectional decoding averages probabilities from the original and generated swapped input after exchanging the forward/backward labels. The weighted variant multiplies the other-class probability by 0.8 before the final decision. The authors selected this factor using training-fold predictions. The ensemble combines all three seeds. Reading both orders improved F1 for every seed. The 0.8 weight reduced F1 for seeds 42 and 13 and improved it for seed 7 and the ensemble.

**Verification.** The table transcribes the supplied Colab log. We also extracted the downloaded ensemble CSV, verified its IDs and order against the public dev file, and reran the organizer scorer. Weighted F1 was 0.8714510417761138, SoftCons 0.9638989169675091 and HardCons 0.9169675090252708. The CSV SHA-256 was `92d61557abd3add5d8a68e25b47bd5519ead9549a6b6996ae1b45ec349790c74`. The exact F1 rounds to the authors’ 0.8715. Matching four decimals does not establish identical predictions across teams.

**Development submission choice.** For highest observed public-dev F1 the team identified seed 13, plain bidirectional, from `seed13/track1_dev_predictions_bidir.csv`. The supplied packaging cell targets `track1_dev_seed13_bidir_08721.zip` with a single root entry `track1_predictions.csv`. Its score comes from the run log. The locally rescored download was the ensemble ZIP. Record a seed-13 upload as completed only when the platform receipt is available. All scores here refer to public development.
