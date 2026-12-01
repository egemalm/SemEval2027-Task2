"""Prospective grouped validation partitions; never change the official split."""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from .data import load_examples, validate_split_integrity
from .experiments import (
    capture_environment,
    create_run,
    dataset_provenance,
    fingerprint,
    write_json,
)
from .labels import LABELS
from .metrics import score_predictions


def normalized_phrase(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def source_components(frame: pd.DataFrame, threshold: float = 0.92) -> tuple[np.ndarray, dict]:
    """Join source IDs and conservative lexical duplicates, without consulting labels.

    Both phrases must match (possibly reversed), with matching language tags.
    Near matches require a character SequenceMatcher ratio >= threshold on BOTH
    sides. This is a lexical audit, not a semantic or pretraining-contamination proof.
    Translations/variants are connected by their public underlying pair_id.
    """
    if not 0 < threshold <= 1:
        raise ValueError("Near-duplicate threshold must be in (0, 1].")
    if "pair_id" not in frame or frame.pair_id.str.strip().eq("").any():
        raise ValueError("Grouping requires nonempty underlying source pair_id values.")
    sources = sorted(set(frame.pair_id))
    parent = {source: source for source in sources}

    def root(source):
        while parent[source] != source:
            parent[source] = parent[parent[source]]
            source = parent[source]
        return source

    def join(first, second):
        a, b = sorted((root(first), root(second)))
        parent[b] = a

    pairs = defaultdict(set)
    for row in frame.itertuples(index=False):
        # Missing languages are explicit unknowns, not assumed translations.
        sides = tuple(
            sorted(
                (
                    (getattr(row, "text1_lang", ""), normalized_phrase(row.text1)),
                    (getattr(row, "text2_lang", ""), normalized_phrase(row.text2)),
                )
            )
        )
        pairs[sides].add(row.pair_id)
    exact = []
    for sides, ids in sorted(pairs.items()):
        ordered = sorted(ids)
        if len(ordered) > 1:
            exact.append({"phrases": sides, "pair_ids": ordered})
        for source in ordered[1:]:
            join(ordered[0], source)

    def similar(first, second):
        if first[0] != second[0]:
            return False
        a, b = first[1], second[1]
        if a == b:
            return True
        if not a or not b or 2 * min(len(a), len(b)) / (len(a) + len(b)) < threshold:
            return False
        # Sort arguments because SequenceMatcher's tie-breaking can be asymmetric.
        matcher = SequenceMatcher(None, *sorted((a, b)), autojunk=False)
        return matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold

    near = []
    keys = sorted(pairs)
    if threshold < 1:
        for i, first in enumerate(keys):
            for second in keys[i + 1 :]:
                matches = (similar(first[0], second[0]) and similar(first[1], second[1])) or (
                    similar(first[0], second[1]) and similar(first[1], second[0])
                )
                if matches:
                    a, b = min(pairs[first]), min(pairs[second])
                    join(a, b)
                    near.append(
                        {
                            "first": first,
                            "second": second,
                            "first_pair_ids": sorted(pairs[first]),
                            "second_pair_ids": sorted(pairs[second]),
                        }
                    )
    groups = np.array([root(source) for source in frame.pair_id])
    return groups, {
        "threshold": threshold,
        "normalization": "NFKC, casefold, Unicode word tokens, collapsed whitespace",
        "rule": "both phrases match at threshold, either direction, same language tags",
        "source_units": len(sources),
        "components": len(set(groups)),
        "normalized_exact_duplicates": exact,
        "near_duplicate_candidates": near,
        "limitation": "No semantic paraphrase or unknown translation-ID linkage detection",
    }


def grouped_partitions(
    frame: pd.DataFrame,
    groups: np.ndarray,
    *,
    seed: int = 2027,
    folds: int = 3,
    holdout_fraction: float = 0.2,
    selection_fraction: float = 0.2,
    excluded_holdout_groups: set[str] | None = None,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    if folds < 2 or not 0 < holdout_fraction < 1 or not 0 < selection_fraction < 1:
        raise ValueError("Need >=2 folds and holdout/selection fractions in (0, 1).")
    if len(frame) != len(groups):
        raise ValueError("Group count must match rows.")
    excluded = excluded_holdout_groups or set()
    eligible = np.flatnonzero([group not in excluded for group in groups])
    splitter = GroupShuffleSplit(n_splits=1, test_size=holdout_fraction, random_state=seed)
    _, reserve = next(splitter.split(eligible, groups=groups[eligible]))
    holdout = np.sort(eligible[reserve])
    pool = np.setdiff1d(np.arange(len(frame)), holdout)

    def split_selection(indices, split_seed):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=selection_fraction, random_state=split_seed
        )
        fit, selection = next(splitter.split(indices, groups=groups[indices]))
        return {"fit": np.sort(indices[fit]), "selection": np.sort(indices[selection])}

    outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    partitions = []
    for number, (fit, assessment) in enumerate(
        outer.split(pool, frame.iloc[pool].label, groups[pool])
    ):
        part = split_selection(pool[fit], seed + number + 1)
        part["assessment"] = np.sort(pool[assessment])
        partitions.append(part)
    confirmation = split_selection(pool, seed + folds + 1)
    # Fail rather than silently changing the seed to obtain a favorable partition.
    for part in [*partitions, confirmation]:
        subsets = [*part.values(), holdout]
        for i, indices in enumerate(subsets):
            if set(frame.iloc[indices].label) != set(LABELS):
                raise ValueError("A partition lacks a task class; revise the declared protocol.")
            for other in subsets[i + 1 :]:
                if set(groups[indices]) & set(groups[other]):
                    raise ValueError("Source/duplicate component crossed a partition boundary.")
    return holdout, partitions, confirmation


def prepare_validation(args) -> Path:
    train = load_examples(args.train_file, require_labels=True)
    dev = load_examples(args.dev_file)  # Used for text-overlap audit only, never labels.
    integrity = validate_split_integrity(train, dev)
    reference = pd.read_csv(args.train_reference, dtype=str, keep_default_na=False)
    score_predictions(args.train_reference, train[["instance_id", "label"]])
    reference = reference.set_index("instance_id", drop=False).loc[train.instance_id]
    for column in ("label", "pair_id", "text1", "text2", "text1_lang", "text2_lang"):
        if column in reference and column in train:
            if reference[column].tolist() != train[column].tolist():
                raise ValueError(f"Training reference {column} differs from participant data.")
    combined = pd.concat([train, dev], ignore_index=True).drop(
        columns=["label", "reverse_pair_id"], errors="ignore"
    )
    all_groups, audit = source_components(combined, args.near_threshold)
    groups = all_groups[: len(train)]
    dev_groups = set(all_groups[len(train) :])
    holdout, folds, confirmation = grouped_partitions(
        train,
        groups,
        seed=args.seed,
        folds=args.folds,
        holdout_fraction=args.holdout_fraction,
        selection_fraction=args.selection_fraction,
        excluded_holdout_groups=dev_groups,
    )
    output = create_run(args.output_dir)
    config = {
        **vars(args),
        **capture_environment(output, torch.device("cpu")),
        "run_kind": "validation_preparation",
        "run_id": output.name,
        "datasets": {
            name: dataset_provenance(path)
            for name, path in (
                ("train", args.train_file),
                ("train_reference", args.train_reference),
                ("dev_text_audit_only", args.dev_file),
            )
        },
        "holdout_policy": "Prospective only: old task checkpoints trained on these rows. "
        "Initialize all new runs from the declared external backbone; "
        "do not score holdout until protocol and candidate are locked.",
    }
    write_json(output / "run_config.json", config)
    audit.update(integrity)
    audit["train_rows_in_dev_linked_components"] = int(np.isin(groups, list(dev_groups)).sum())
    audit["train_components"] = len(set(groups))
    write_json(output / "duplicate_audit.json", audit)
    assignments = train[["instance_id", "pair_id"]].copy()
    assignments["component"] = groups
    assignments["reservation"] = np.where(
        np.isin(np.arange(len(train)), holdout), "holdout", "search"
    )
    manifest = {"folds": [], "seed": args.seed, "rows": {}}

    def export(folder, subsets, *, reserve=False):
        folder.mkdir()
        paths = {}
        for name, indices in subsets.items():
            examples = train.iloc[indices].drop(columns="reverse_pair_id", errors="ignore")
            if reserve or name == "assessment":
                examples = examples.drop(columns="label")
            example_path = folder / f"{name}.csv"
            reference_path = folder / f"{name}_reference.csv"
            examples.to_csv(example_path, index=False, lineterminator="\n")
            reference.iloc[indices].to_csv(reference_path, index=False, lineterminator="\n")
            paths[name] = str(example_path.relative_to(output))
            paths[name + "_reference"] = str(reference_path.relative_to(output))
            manifest["rows"][str(example_path.relative_to(output))] = len(indices)
        return paths

    for number, part in enumerate(folds):
        manifest["folds"].append(export(output / f"fold_{number}", part))
        assignments[f"fold_{number}"] = "holdout"
        for role, indices in part.items():
            assignments.loc[indices, f"fold_{number}"] = role
    manifest["confirmation"] = export(output / "confirmation", confirmation)
    manifest["holdout"] = export(output / "reserved", {"holdout": holdout}, reserve=True)
    assignments.to_csv(output / "assignments.csv", index=False)
    manifest["files_sha256"] = {
        str(p.relative_to(output)): fingerprint(p)["sha256"] for p in sorted(output.rglob("*.csv"))
    }
    write_json(output / "partition_manifest.json", manifest)
    print(f"Prepared grouped partitions (no training or holdout scoring): {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-file",
        type=Path,
        default=Path("data/raw/train/dico_nli_train_track1_participant_labeled.csv"),
    )
    parser.add_argument(
        "--train-reference",
        type=Path,
        default=Path("data/raw/train/dico_nli_train_track1_reference.csv"),
    )
    parser.add_argument(
        "--dev-file",
        type=Path,
        default=Path("data/raw/dev/dico_nli_dev_track1_participant_labeled.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/validation"))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--selection-fraction", type=float, default=0.2)
    parser.add_argument("--near-threshold", type=float, default=0.92)
    prepare_validation(parser.parse_args())


if __name__ == "__main__":
    main()
