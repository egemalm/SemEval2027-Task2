#!/usr/bin/env python3
"""Colab-only experiment: two prespecified equal-weight saved-logit ensembles.

No weight, temperature, threshold, seed or checkpoint search. Results are
exploratory public-dev evidence, not untouched generalization estimates.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from analyze_saved_runs import BASELINE, SETTINGS, UNWEIGHTED, analyze_run

from dico_nli.compare import compare_runs
from dico_nli.data import load_examples, validate_split_integrity
from dico_nli.decode import decode_logits
from dico_nli.experiments import (
    capture_environment,
    create_run,
    dataset_provenance,
    fingerprint,
    training_log,
    write_json,
)
from dico_nli.labels import LABEL_TO_ID, LABELS, REVERSAL_MAP
from dico_nli.metrics import score_predictions
from dico_nli.score import run_official_scorer

REPO = Path(__file__).resolve().parents[1]


def aggregate_logits(arrays: list[np.ndarray], method: str) -> np.ndarray:
    values = np.asarray(arrays, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] < 2 or values.shape[2] != len(LABELS):
        raise ValueError("Need >=2 aligned (rows, four labels) logit arrays.")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite source logits.")
    if method == "mean_logits":
        return values.mean(axis=0)
    if method != "mean_probabilities":
        raise ValueError("Unknown prespecified aggregation method.")
    shifted = values - values.max(axis=2, keepdims=True)
    log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=2, keepdims=True))
    # Stable log(mean(softmax)); joint decoding then sums log probabilities.
    return np.logaddexp.reduce(log_probabilities, axis=0) - np.log(len(values))


def paired_intervals(
    reference: pd.DataFrame,
    before: list[str],
    after: list[str],
    *,
    draws: int = 10000,
    seed: int = 2027,
) -> dict:
    """Conditional pair-cluster bootstrap; official point scores are computed separately."""
    if len(before) != len(reference) or len(after) != len(reference) or draws < 1:
        raise ValueError("Aligned predictions and positive bootstrap draws are required.")
    group_index, groups = pd.factorize(reference.pair_id, sort=True)
    weights = np.random.default_rng(seed).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=draws
    )
    gold = np.array([LABEL_TO_ID[x] for x in reference.label])
    lookup = {value: i for i, value in enumerate(reference.instance_id)}
    sampled = []
    for predictions in (before, after):
        pred = np.array([LABEL_TO_ID[x] for x in predictions])
        counts = np.zeros((len(groups), 19), dtype=np.int64)
        np.add.at(counts, (group_index, gold * 4 + pred), 1)
        seen = set()
        for i, row in enumerate(reference.itertuples(index=False)):
            if not row.reverse_pair_id or row.instance_id in seen:
                continue
            j = lookup[row.reverse_pair_id]
            if row.label not in REVERSAL_MAP or reference.iloc[j].label != REVERSAL_MAP[row.label]:
                raise ValueError("Invalid reversible gold pair.")
            counts[group_index[i], 16:] += [
                predictions[i] in REVERSAL_MAP and predictions[j] == REVERSAL_MAP[predictions[i]],
                pred[i] == gold[i] and pred[j] == gold[j],
                1,
            ]
            seen.update((row.instance_id, row.reverse_pair_id))
        sampled_counts = weights @ counts
        matrix = sampled_counts[:, :16].reshape(-1, 4, 4)
        support, predicted = matrix.sum(axis=2), matrix.sum(axis=1)
        denominator = support + predicted
        f1 = np.divide(
            2 * np.diagonal(matrix, axis1=1, axis2=2),
            denominator,
            out=np.zeros_like(support, dtype=float),
            where=denominator > 0,
        )
        consistency = np.divide(
            sampled_counts[:, 16:18],
            sampled_counts[:, 18:19],
            out=np.full((draws, 2), np.nan),
            where=sampled_counts[:, 18:19] > 0,
        )
        sampled.append(
            np.column_stack(((support * f1).sum(axis=1) / support.sum(axis=1), consistency))
        )
    delta = 100 * (sampled[1] - sampled[0])
    return {
        "draws": draws,
        "seed": seed,
        "unit": "pair_id",
        "source_units": len(groups),
        "delta_percentage_points_95_percentile": {
            name: np.nanquantile(delta[:, i], [0.025, 0.975]).tolist()
            for i, name in enumerate(("weighted_f1", "soft_cons", "hard_cons"))
        },
        "limitation": "Conditional on selected dev checkpoints; no seed variance, "
        "selection/multiple-comparison correction or semantic duplicate grouping.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=REPO / "docs/experiments")
    parser.add_argument("--data-dir", type=Path, default=REPO / "data/raw")
    parser.add_argument("--official-cache", type=Path, default=REPO / ".cache/official_dico_nli")
    parser.add_argument("--output-dir", type=Path, default=Path("results/experiments"))
    args = parser.parse_args()
    # User's workflow deliberately executes research experiments only on Colab.
    if "COLAB_RELEASE_TAG" not in os.environ and "google.colab" not in sys.modules:
        raise RuntimeError("Run this experiment in Google Colab, not on the local workstation.")
    compare_runs(args.evidence_dir, archived=True)  # Verify immutable evidence manifest.
    paths = {
        "train": args.data_dir / "train/dico_nli_train_track1_participant_labeled.csv",
        "dev": args.data_dir / "dev/dico_nli_dev_track1_participant_labeled.csv",
        "dev_reference": args.data_dir / "dev/dico_nli_dev_track1_reference.csv",
    }
    train, dev = (load_examples(paths[name], require_labels=True) for name in ("train", "dev"))
    reference = pd.read_csv(paths["dev_reference"], dtype=str, keep_default_na=False)
    reference = (
        reference.set_index("instance_id", drop=False).loc[dev.instance_id].reset_index(drop=True)
    )
    audit = validate_split_integrity(train, dev)
    # Fix both methods before scoring; never choose weights from development labels.
    for method in ("mean_logits", "mean_probabilities"):
        output = create_run(args.output_dir)
        write_json(output / "status.json", {"status": "running"})
        with training_log(output):
            try:
                configs, arrays, members = [], [], []
                for member in (BASELINE, UNWEIGHTED):
                    raw = args.evidence_dir / member
                    _, _, source_config = analyze_run(
                        raw,
                        output / "verified_sources" / member,
                        paths,
                        dev,
                        reference,
                        args.official_cache,
                    )
                    configs.append(source_config)
                    arrays.append(np.load(raw / "dev_logits.npy", allow_pickle=False))
                    members.append(
                        {
                            "run_id": member,
                            "config": source_config,
                            "logits": fingerprint(raw / "dev_logits.npy"),
                            "weight": 0.5,
                        }
                    )
                config = {
                    **{key: configs[0][key] for key in SETTINGS},
                    **capture_environment(output, torch.device("cpu")),
                    "run_id": output.name,
                    "run_kind": "saved_logits_ensemble",
                    "aggregation": method,
                    "members": members,
                    "label_order": list(LABELS),
                    "model_name": f"equal_ensemble/{method}",
                    "class_weight": "balanced+none",
                    "datasets": {name: dataset_provenance(path) for name, path in paths.items()},
                    "checkpoint_location": None,
                    "checkpoint_note": "No new training; source checkpoints remain external.",
                    "selection_policy": "Fixed equal weights; both methods reported, no tuning.",
                    "official_scorer_files": configs[0]["official_scorer_files"],
                }
                write_json(output / "run_config.json", config)
                write_json(output / "split_audit.json", audit)
                logits = aggregate_logits(arrays, method)
                np.save(output / "dev_logits.npy", logits)
                before = pd.read_csv(
                    args.evidence_dir / UNWEIGHTED / "predictions_dev_joint.csv", dtype=str
                ).label.tolist()
                for decode in ("independent", "joint"):
                    labels = decode_logits(dev.drop(columns="label"), logits, strategy=decode)
                    predictions = pd.DataFrame({"instance_id": dev.instance_id, "label": labels})
                    prediction_path = output / f"predictions_dev_{decode}.csv"
                    predictions.to_csv(prediction_path, index=False, lineterminator="\n")
                    official = run_official_scorer(
                        args.official_cache,
                        paths["dev_reference"],
                        prediction_path,
                        output / f"official_{decode}",
                    )
                    local = score_predictions(paths["dev_reference"], predictions)
                    for metric in ("weighted_f1", "soft_cons", "hard_cons"):
                        if not np.isclose(local[metric], official[metric], rtol=0, atol=1e-12):
                            raise ValueError("Official scorer parity failure.")
                    write_json(
                        output / f"comparison_{decode}.json",
                        {
                            "baseline": UNWEIGHTED + "/joint",
                            **paired_intervals(reference, before, labels),
                        },
                    )
                    print(
                        method,
                        decode,
                        {m: official[m] for m in ("weighted_f1", "soft_cons", "hard_cons")},
                    )
            except BaseException as error:
                write_json(output / "status.json", {"status": "failed", "error": str(error)})
                raise
            write_json(output / "status.json", {"status": "completed"})
    subprocess.run(
        [
            sys.executable,
            "-m",
            "dico_nli.compare",
            "--results-dir",
            str(args.output_dir),
            "--archived-dir",
            str(args.evidence_dir),
            "--include-ensembles",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
