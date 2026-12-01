"""Compare completed actual training runs and decoding methods as a CSV table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .experiments import fingerprint


def compare_runs(
    root: Path,
    include_smoke: bool = False,
    *,
    archived: bool = False,
    include_ensembles: bool = False,
) -> pd.DataFrame:
    manifest = None
    if archived:
        manifest = json.loads((root / "manifest.json").read_text())
        for name, digest in manifest.items():
            if fingerprint(root / name)["sha256"] != digest:
                raise ValueError(f"Archived evidence differs from manifest: {name}")
    rows = []
    for path in sorted(root.rglob("run_config.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        run_dir = path.parent
        status_file = run_dir / "status.json"
        if archived:
            required = [
                path,
                *(run_dir / f"official_{d}/scores.json" for d in ("independent", "joint")),
            ]
            if any(str(p.relative_to(root)) not in manifest for p in required):
                raise ValueError(f"Unmanifested archived evidence: {run_dir}")
        else:
            if not status_file.is_file():
                continue
            status = json.loads(status_file.read_text())
            if status["status"] != "completed":
                continue
        allowed = {"training"}
        if include_smoke:
            allowed.add("cpu_smoke")
        if include_ensembles:
            allowed.add("saved_logits_ensemble")
        if config["run_kind"] not in allowed:
            continue
        for decode in ("independent", "joint"):
            scores = run_dir / f"official_{decode}" / "scores.json"
            if not scores.is_file():
                continue
            metrics = json.loads(scores.read_text())
            rows.append(
                {
                    "run_id": config["run_id"],
                    "decode": decode,
                    "run_kind": config["run_kind"],
                    "evidence": "archived_partial" if archived else "completed_run",
                    **{name: metrics[name] for name in ("weighted_f1", "soft_cons", "hard_cons")},
                    "model": config["model_name"],
                    "revision": config["resolved_model_revision"],
                    **{
                        name: config[name]
                        for name in (
                            "seed",
                            "learning_rate",
                            "weight_decay",
                            "warmup_ratio",
                            "epochs",
                            "patience",
                            "batch_size",
                            "max_length",
                            "class_weight",
                            "selection_metric",
                            "git_commit",
                            "git_dirty",
                            "deterministic",
                        )
                    },
                    "config_file": str(path),
                    "train_sha256": config["datasets"]["train"]["sha256"],
                    "dev_sha256": config["datasets"]["dev"]["sha256"],
                }
            )
    return pd.DataFrame(rows)


def compare_grouped_runs(root: Path) -> pd.DataFrame:
    """Keep outer assessment results separate from ordinary development selection scores."""
    rows = []
    for path in sorted(root.rglob("assessment_summary.json")):
        run_dir = path.parent
        status_path = run_dir / "status.json"
        if not status_path.exists() or json.loads(status_path.read_text())["status"] != "completed":
            continue
        config = json.loads((run_dir / "run_config.json").read_text())
        if config.get("run_kind") != "grouped_cv_suite":
            continue
        summary = json.loads(path.read_text())
        folds = pd.DataFrame(summary["folds"])
        for decode, scores in summary["pooled_official"].items():
            row = {
                "run_id": config["run_id"],
                "recipe": config["recipe"],
                "seed": config["seed"],
                "decode": decode,
                "evaluation": "outer_out_of_fold",
                "partition_sha256": config["partition_manifest"]["sha256"],
                "config_file": str(run_dir / "run_config.json"),
            }
            for metric in ("weighted_f1", "soft_cons", "hard_cons"):
                row[metric] = scores[metric]
                values = folds.loc[folds.decode.eq(decode), metric]
                row[metric + "_fold_mean"] = values.mean()
                row[metric + "_fold_std"] = values.std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/experiments"))
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--include-ensembles", action="store_true")
    parser.add_argument("--grouped", action="store_true", help="Compare only outer CV assessments.")
    parser.add_argument(
        "--archived-dir",
        type=Path,
        help="Also compare manifest-verified partial snapshots; never invent completion metadata.",
    )
    parser.add_argument(
        "--diff",
        nargs=2,
        metavar=("RUN_ID_A", "RUN_ID_B"),
        help="Print exact configuration differences between two runs.",
    )
    args = parser.parse_args()
    if args.grouped:
        if args.archived_dir or args.diff or args.include_smoke or args.include_ensembles:
            parser.error("--grouped must be used separately from development/smoke comparisons.")
        grouped = compare_grouped_runs(args.results_dir)
        if grouped.empty:
            print("No completed grouped CV suites found.")
        else:
            print(grouped.to_csv(index=False), end="")
            print(
                "Compare matched seeds and partition hashes. Fold SD is descriptive, not a CI.",
                file=sys.stderr,
            )
        return
    if args.diff:
        configs = []
        for run_id in args.diff:
            paths = list(args.results_dir.glob(f"{run_id}/run_config.json"))
            if len(paths) != 1:
                parser.error(f"Expected exactly one configuration for {run_id}.")
            configs.append(json.loads(paths[0].read_text()))
        first, second = configs
        print(
            json.dumps(
                {
                    key: {"a": first.get(key), "b": second.get(key)}
                    for key in sorted(first.keys() | second.keys())
                    if first.get(key) != second.get(key)
                },
                indent=2,
            )
        )
        return
    frame = compare_runs(
        args.results_dir, args.include_smoke, include_ensembles=args.include_ensembles
    )
    if args.archived_dir:
        frame = pd.concat(
            [frame, compare_runs(args.archived_dir, archived=True)], ignore_index=True
        )
    if frame.empty:
        print("No completed training runs with official metrics found.")
        return
    print(frame.to_csv(index=False), end="")
    for hashes, group in frame.groupby(["train_sha256", "dev_sha256"]):
        print(f"Dataset group: train={hashes[0][:12]} dev={hashes[1][:12]}", file=sys.stderr)
        for metric in ("weighted_f1", "soft_cons", "hard_cons"):
            best = group.loc[group[metric].idxmax()]
            print(
                f"Best {metric}: {best['run_id']} / {best['decode']} = {best[metric]:.6f}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
