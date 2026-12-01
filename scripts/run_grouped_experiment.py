#!/usr/bin/env python3
"""Plan or run one declared grouped-CV recipe on Colab CUDA; never score the holdout."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dico_nli.decode import decode_logits
from dico_nli.experiments import (
    capture_environment,
    create_run,
    fingerprint,
    training_log,
    write_json,
)
from dico_nli.metrics import score_predictions
from dico_nli.score import run_official_scorer

REPO = Path(__file__).resolve().parents[1]


def training_command(
    partitions: Path, fold: dict, output: Path, settings: dict, seed: int, cache: Path
) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "-m",
        "dico_nli.train",
        "--train-file",
        str(partitions / fold["fit"]),
        "--dev-file",
        str(partitions / fold["selection"]),
        "--reference-file",
        str(partitions / fold["selection_reference"]),
        "--output-dir",
        str(output),
        "--device",
        "cuda",
        "--seed",
        str(seed),
        "--official-cache",
        str(cache),
    ]
    for name, value in settings.items():
        if name == "external_resources":
            continue
        if isinstance(value, bool):
            if value:
                command.append("--" + name.replace("_", "-"))
        else:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    return command


def verify_partitions(partitions: Path) -> dict:
    manifest = json.loads((partitions / "partition_manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        if fingerprint(partitions / name)["sha256"] != expected:
            raise ValueError(f"Frozen partition was modified: {name}")
    assignments = pd.read_csv(partitions / "assignments.csv", dtype=str, keep_default_na=False)
    if assignments.instance_id.duplicated().any():
        raise ValueError("Duplicate IDs in assignments.")
    for number, fold in enumerate(manifest["folds"]):
        for role in ("fit", "selection", "assessment"):
            path = partitions / fold[role]
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
            expected = assignments.loc[assignments[f"fold_{number}"].eq(role), "instance_id"]
            if frame.instance_id.tolist() != expected.tolist():
                raise ValueError(f"Partition IDs do not match assignments: {path}")
        roles = assignments.groupby("component")[f"fold_{number}"].nunique()
        if roles.max() != 1:
            raise ValueError("A duplicate/source group crosses a fold boundary.")
        if (
            not assignments.loc[assignments.reservation.eq("holdout"), f"fold_{number}"]
            .eq("holdout")
            .all()
        ):
            raise ValueError("Reserved holdout entered a CV fold.")
    assessments = (assignments.filter(regex=r"^fold_\d+$") == "assessment").sum(axis=1)
    if not (assessments == assignments.reservation.eq("search").astype(int)).all():
        raise ValueError("Search rows must be assessed exactly once per CV suite.")
    return manifest


def run(args) -> Path:
    partitions = args.partitions.resolve()
    manifest = verify_partitions(partitions)
    recipe_file = args.recipes.resolve()
    recipe = json.loads(recipe_file.read_text())
    if args.recipe not in recipe["recipes"]:
        raise ValueError(f"Unknown recipe: {args.recipe}")
    if args.seed not in recipe["replication_seeds"]:
        raise ValueError("Use a seed declared in the protocol, not a best-seed search.")
    if args.execute and not torch.cuda.is_available():
        raise RuntimeError("Execution requires a Colab/CUDA runtime. Plan mode needs no GPU.")
    settings = {**recipe["common"], **recipe["recipes"][args.recipe]}
    output = create_run(args.output_dir.resolve())
    config = {
        "run_id": output.name,
        "run_kind": "grouped_cv_suite",
        "recipe": args.recipe,
        "seed": args.seed,
        "settings": settings,
        "protocol": recipe,
        "partition_manifest": fingerprint(partitions / "partition_manifest.json"),
        "partition_config": json.loads((partitions / "run_config.json").read_text()),
        "recipe_file": fingerprint(recipe_file),
        "assessment_policy": "Outer assessment is never used for checkpoint selection. "
        "Comparing recipes uses outer CV; final confirmation stays reserved.",
        **capture_environment(output, torch.device("cuda" if args.execute else "cpu")),
    }
    write_json(output / "run_config.json", config)
    commands = [
        training_command(
            partitions,
            fold,
            output / f"fold_{i}",
            settings,
            args.seed,
            args.official_cache.resolve(),
        )
        for i, fold in enumerate(manifest["folds"])
    ]
    write_json(output / "commands.json", {"training": commands})
    write_json(output / "status.json", {"status": "running" if args.execute else "planned"})
    if not args.execute:
        print(f"Plan only; no model loaded or trained. Inspect {output / 'commands.json'}")
        return output
    with training_log(output):
        try:
            records, predictions, references = [], {"independent": [], "joint": []}, []
            for number, (fold, command) in enumerate(zip(manifest["folds"], commands, strict=True)):
                print(f"Recipe={args.recipe}, seed={args.seed}, outer fold={number}", flush=True)
                subprocess.run(command, cwd=REPO, check=True)
                (run_config_path,) = (output / f"fold_{number}").glob("*/run_config.json")
                checkpoint_run = run_config_path.parent
                reference = partitions / fold["assessment_reference"]
                references.append(pd.read_csv(reference, dtype=str, keep_default_na=False))
                logits_path = checkpoint_run / "assessment_logits.npy"
                assessment_path = partitions / fold["assessment"]
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "dico_nli.predict",
                        "--model-dir",
                        str(checkpoint_run / "best_model"),
                        "--input-file",
                        str(assessment_path),
                        "--output-file",
                        str(checkpoint_run / "predictions_assessment_independent.csv"),
                        "--logits-file",
                        str(logits_path),
                        "--decode",
                        "independent",
                        "--device",
                        "cuda",
                        "--seed",
                        str(args.seed),
                    ],
                    cwd=REPO,
                    check=True,
                )
                frame = pd.read_csv(assessment_path, dtype=str, keep_default_na=False)
                logits = np.load(logits_path, allow_pickle=False)
                write_json(
                    checkpoint_run / "assessment_config.json",
                    {
                        "input": fingerprint(assessment_path),
                        "reference": fingerprint(reference),
                        "checkpoint_run": fingerprint(run_config_path),
                        "logits": fingerprint(logits_path),
                        "policy": "Both decoders use one checkpoint and one inference pass.",
                    },
                )
                for decode in predictions:
                    prediction_path = checkpoint_run / f"predictions_assessment_{decode}.csv"
                    if decode == "joint":
                        pd.DataFrame(
                            {
                                "instance_id": frame.instance_id,
                                "label": decode_logits(frame, logits, strategy="joint"),
                            }
                        ).to_csv(prediction_path, index=False, lineterminator="\n")
                    predicted = pd.read_csv(prediction_path, dtype=str, keep_default_na=False)
                    predictions[decode].append(predicted)
                    scores = run_official_scorer(
                        args.official_cache,
                        reference,
                        prediction_path,
                        checkpoint_run / f"official_assessment_{decode}",
                    )
                    local = score_predictions(reference, predicted)
                    for metric in ("weighted_f1", "soft_cons", "hard_cons"):
                        if not np.isclose(local[metric], scores[metric], rtol=0, atol=1e-12):
                            raise ValueError("Assessment scorer parity failure.")
                    records.append(
                        {
                            "fold": number,
                            "decode": decode,
                            **{m: scores[m] for m in ("weighted_f1", "soft_cons", "hard_cons")},
                        }
                    )
            # Preserve original participant order in pooled out-of-fold predictions.
            assignments = pd.read_csv(partitions / "assignments.csv", dtype=str)
            order = assignments.loc[assignments.reservation.eq("search"), "instance_id"]
            pooled = output / "out_of_fold"
            pooled.mkdir()
            ref_path = pooled / "reference.csv"
            pd.concat(references).set_index("instance_id").loc[order].reset_index().to_csv(
                ref_path, index=False
            )
            pooled_scores = {}
            for decode, frames in predictions.items():
                path = pooled / f"predictions_{decode}.csv"
                pd.concat(frames).set_index("instance_id").loc[order].reset_index().to_csv(
                    path, index=False
                )
                pooled_scores[decode] = run_official_scorer(
                    args.official_cache, ref_path, path, pooled / f"official_{decode}"
                )
            table = pd.DataFrame(records)
            table.to_csv(output / "fold_metrics.csv", index=False)
            write_json(
                output / "assessment_summary.json",
                {
                    "recipe": args.recipe,
                    "seed": args.seed,
                    "pooled_official": pooled_scores,
                    "folds": records,
                    "limitation": "One seed; folds share training data. No holdout evaluated.",
                },
            )
            print("Outer assessment:")
            print(table.to_string(index=False))
            for decode, scores in pooled_scores.items():
                print(decode, {m: scores[m] for m in ("weighted_f1", "soft_cons", "hard_cons")})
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
                str(args.output_dir.resolve()),
                "--grouped",
            ],
            cwd=REPO,
            check=True,
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--recipes", type=Path, default=REPO / "configs/research.json")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/experiments"))
    parser.add_argument("--official-cache", type=Path, default=REPO / ".cache/official_dico_nli")
    parser.add_argument("--execute", action="store_true", help="Train on CUDA; default only plans.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
