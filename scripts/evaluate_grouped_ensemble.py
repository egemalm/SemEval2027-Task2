"""Score the fixed 50/50 base_none + base_balanced ensemble on matched outer folds in Colab."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate_fixed_ensembles import aggregate_logits

from dico_nli.data import load_examples
from dico_nli.decode import decode_logits
from dico_nli.experiments import (
    capture_environment,
    create_run,
    fingerprint,
    training_log,
    write_json,
)
from dico_nli.labels import LABELS
from dico_nli.score import run_official_scorer

MODES = ("independent", "joint")
METRICS = ("weighted_f1", "soft_cons", "hard_cons")
DEFAULT_ROOT = Path("/content/drive/MyDrive/DiCoNLI/research")
DEFAULT_PARTITIONS = "20261104T234012Z-0a8018aa"
DEFAULT_SUITES = ("20261105T000239Z-7a8a7bd2", "20261105T002840Z-811d5bc3")
REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def verified(path, expected):
    record = fingerprint(path)
    if record["sha256"] != expected:
        raise ValueError(f"Content differs from its recorded hash: {path}")
    return record


def load_fold(suite, number, partition, spec, frame, config, scorer_hashes):
    (child,) = (suite / f"fold_{number}").glob("*/run_config.json")
    trained = read(child)
    directory = child.parent
    recorded = read(directory / "assessment_config.json")
    if read(directory / "status.json")["status"] != "completed":
        raise ValueError(f"Incomplete fold: {directory}")
    if trained["label_order"] != list(LABELS) or trained["seed"] != config["seed"]:
        raise ValueError(f"Incompatible label order or seed: {directory}")
    if trained["official_scorer_files"] != scorer_hashes:
        raise ValueError(f"Official scorer differs from source training run: {directory}")
    for key in ("class_weight", "model_name", "model_revision", "reset_classifier"):
        if trained[key] != config["settings"][key]:
            raise ValueError(f"Fold training setting differs: {key}")
    if trained["resolved_model_revision"] != config["settings"]["model_revision"]:
        raise ValueError(f"Unexpected source revision: {directory}")
    for role, field in (("fit", "train"), ("selection", "dev")):
        if manifest_hash(partition, spec, role) != trained["datasets"][field]["sha256"]:
            raise ValueError(f"Fold partition differs: {role}")
    for role, key in (("assessment", "input"), ("assessment_reference", "reference")):
        if manifest_hash(partition, spec, role) != recorded[key]["sha256"]:
            raise ValueError(f"Assessment partition differs: {role}")
    source = verified(child, recorded["checkpoint_run"]["sha256"])
    logits_path = directory / "assessment_logits.npy"
    logits_record = verified(logits_path, recorded["logits"]["sha256"])
    logits = np.load(logits_path, allow_pickle=False)
    for mode in MODES:
        pred = pd.read_csv(
            directory / f"predictions_assessment_{mode}.csv", dtype=str, keep_default_na=False
        )
        if (
            list(pred.columns) != ["instance_id", "label"]
            or pred.instance_id.tolist() != frame.instance_id.tolist()
            or pred.label.tolist() != decode_logits(frame, logits, strategy=mode)
        ):
            raise ValueError(f"Source logits do not reproduce aligned predictions: {directory}")
    return logits, {
        "config": source,
        "revision": trained["resolved_model_revision"],
        "logits": logits_record,
        "checkpoint": trained["checkpoint_location"],
    }


def manifest_hash(partition, spec, role):
    return partition["files_sha256"][spec[role]]


def run(root, partitions, suites, cache):
    manifest_path = partitions / "partition_manifest.json"
    partition = read(manifest_path)
    partition_id = fingerprint(manifest_path)
    suite_configs = [read(s / "run_config.json") for s in suites]
    for suite, config, recipe in zip(
        suites, suite_configs, ("base_none", "base_balanced"), strict=True
    ):
        if (
            read(suite / "status.json")["status"] != "completed"
            or config["recipe"] != recipe
            or config["run_kind"] != "grouped_cv_suite"
            or config["partition_manifest"]["sha256"] != partition_id["sha256"]
        ):
            raise ValueError(f"Expected completed {recipe} on the supplied partitions.")
    seed = suite_configs[0]["seed"]
    if suite_configs[1]["seed"] != seed:
        raise ValueError("Both members must use the same seed.")
    verified(partitions / "assignments.csv", partition["files_sha256"]["assignments.csv"])
    assignments = pd.read_csv(partitions / "assignments.csv", dtype=str, keep_default_na=False)
    order = assignments.loc[assignments.reservation.eq("search"), "instance_id"]
    for method in ("mean_logits", "mean_probabilities"):
        output = create_run(root / "experiments")
        write_json(output / "status.json", {"status": "running"})
        with training_log(output):
            try:
                config = {
                    **capture_environment(output, torch.device("cpu")),
                    "run_id": output.name,
                    "run_kind": "grouped_cv_suite",
                    "experiment_type": "saved_outer_fold_logits_ensemble",
                    "recipe": "base_equal_" + method,
                    "seed": seed,
                    "aggregation": method,
                    "weights": [0.5, 0.5],
                    "label_order": list(LABELS),
                    "partition_manifest": partition_id,
                    "members": suite_configs,
                    "official_scorer_files": {
                        p.name: fingerprint(p)["sha256"]
                        for p in sorted((cache / "evaluation_functions").glob("*.py"))
                    },
                    "selection": "Fixed members, two predefined pooling methods, both decoders. "
                    "Each member uses its original inner-selected fold checkpoint.",
                    "source_checkpoints_by_fold": {},
                }
                write_json(output / "run_config.json", config)
                predictions = {mode: [] for mode in MODES}
                records, references = [], []
                for number, spec in enumerate(partition["folds"]):
                    dst = output / f"fold_{number}"
                    dst.mkdir()
                    input_path, reference = (
                        partitions / spec[r] for r in ("assessment", "assessment_reference")
                    )
                    for role, path in (
                        ("assessment", input_path),
                        ("assessment_reference", reference),
                    ):
                        verified(path, manifest_hash(partition, spec, role))
                    frame = load_examples(input_path)
                    expected = assignments.loc[
                        assignments.reservation.eq("search")
                        & assignments[f"fold_{number}"].eq("assessment"),
                        "instance_id",
                    ]
                    if frame.instance_id.tolist() != expected.tolist() or {
                        "label",
                        "reverse_pair_id",
                    } & set(frame.columns):
                        raise ValueError("Expected unlabeled outer assessment in the frozen order.")
                    members = [
                        load_fold(
                            s, number, partition, spec, frame, c, config["official_scorer_files"]
                        )
                        for s, c in zip(suites, suite_configs, strict=True)
                    ]
                    config["source_checkpoints_by_fold"][number] = [m[1] for m in members]
                    write_json(output / "run_config.json", config)
                    scores = aggregate_logits([m[0] for m in members], method)
                    np.save(dst / "assessment_logits.npy", scores)
                    for mode in MODES:
                        pred = pd.DataFrame(
                            {
                                "instance_id": frame.instance_id,
                                "label": decode_logits(frame, scores, strategy=mode),
                            }
                        )
                        path = dst / f"predictions_assessment_{mode}.csv"
                        pred.to_csv(path, index=False, lineterminator="\n")
                        predictions[mode].append(pred)
                        official = run_official_scorer(
                            cache, reference, path, dst / f"official_{mode}"
                        )
                        records.append(
                            {"fold": number, "decode": mode, **{m: official[m] for m in METRICS}}
                        )
                    references.append(pd.read_csv(reference, dtype=str, keep_default_na=False))
                pooled = output / "out_of_fold"
                pooled.mkdir()

                def pool(frames, path):
                    combined = pd.concat(frames).set_index("instance_id", verify_integrity=True)
                    if set(combined.index) != set(order) or order.duplicated().any():
                        raise ValueError("Pooled IDs must cover each outer row once.")
                    combined.loc[order].to_csv(path, lineterminator="\n")

                ref_path = pooled / "reference.csv"
                pool(references, ref_path)
                pooled_scores = {}
                for mode in MODES:
                    path = pooled / f"predictions_{mode}.csv"
                    pool(predictions[mode], path)
                    pooled_scores[mode] = run_official_scorer(
                        cache, ref_path, path, pooled / f"official_{mode}"
                    )
                pd.DataFrame(records).to_csv(output / "fold_metrics.csv", index=False)
                write_json(
                    output / "assessment_summary.json",
                    {
                        "recipe": config["recipe"],
                        "seed": seed,
                        "folds": records,
                        "pooled_official": pooled_scores,
                        "scope": "Exploratory matched outer CV.",
                    },
                )
                print(f"Saved {method}: {output}")
            except BaseException as error:
                write_json(output / "status.json", {"status": "failed", "error": str(error)})
                raise
            write_json(output / "status.json", {"status": "completed"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--partition-id", default=DEFAULT_PARTITIONS)
    parser.add_argument("--suite-ids", nargs=2, default=DEFAULT_SUITES)
    args = parser.parse_args()
    if "COLAB_RELEASE_TAG" not in os.environ:
        try:
            import google.colab  # noqa: F401
        except ImportError as error:
            raise RuntimeError("Run this experiment in Google Colab.") from error
    root = args.root.resolve()
    run(
        root,
        root / "validation" / args.partition_id,
        [root / "experiments" / s for s in args.suite_ids],
        REPO / ".cache/official_dico_nli",
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "dico_nli.compare",
            "--grouped",
            "--results-dir",
            str(root / "experiments"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
