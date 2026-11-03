"""Small, local experiment records and comparisons; no tracking service required."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import traceback
import uuid
import zipfile
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import torch

METRICS = ("weighted_f1", "soft_cons", "hard_cons")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_provenance(path: Path) -> dict:
    result = {"path": str(path.resolve()), "sha256": file_hash(path)}
    # A manifest is attribution only if its hash actually matches these bytes.
    for parent in (path.parent, path.parent.parent):
        manifest_path = parent / "provenance.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            relative = path.relative_to(parent).as_posix()
            expected = manifest.get("files", {}).get(relative)
            if expected is not None:
                if expected != result["sha256"]:
                    raise ValueError(f"Asset differs from its provenance manifest: {path}")
                result["source"] = {k: manifest[k] for k in ("repository", "revision")}
                break
    return result


def git_output(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def create_run(output_dir: Path | None) -> tuple[str, Path]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:8]
    destination = output_dir or Path("results/experiments") / run_id
    # Even incomplete runs are retained: explicitly choose a new directory to retry.
    destination.mkdir(parents=True, exist_ok=False)
    return run_id, destination


def record_environment(output_dir: Path, device: torch.device) -> dict:
    software = {
        distribution.metadata["Name"]: distribution.version
        for distribution in importlib.metadata.distributions()
        if distribution.metadata["Name"]
    }
    hardware = {
        "device": str(device),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    if device.type == "cuda":
        hardware["gpu_name"] = torch.cuda.get_device_name(device)
        hardware["gpu_memory_bytes"] = torch.cuda.get_device_properties(device).total_memory
    write_json(
        output_dir / "environment.json",
        {
            "python": sys.version,
            "software": software,
            "hardware": hardware,
        },
    )
    (output_dir / "working_tree.patch").write_text(
        git_output("diff", "HEAD") or "", encoding="utf-8"
    )
    # Include new, uncommitted Python files as well as tracked code, but never data or secrets.
    source_files = [
        PROJECT_ROOT / name
        for name in (
            "pyproject.toml",
            "Makefile",
            "README.md",
            "AGENTS.md",
            ".gitignore",
        )
    ]
    for directory in ("src", "scripts", "tests"):
        source_files.extend((PROJECT_ROOT / directory).rglob("*.py"))
    source_files.extend((PROJECT_ROOT / "scripts").glob("*.ps1"))
    with zipfile.ZipFile(output_dir / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_files:
            if path.is_file():
                archive.write(path, path.relative_to(PROJECT_ROOT))
    return {
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--porcelain"),
        "source_sha256": file_hash(output_dir / "source.zip"),
    }


class _Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False


@contextmanager
def run_logging(output_dir: Path, run_id: str):
    status_path = output_dir / "status.json"
    write_json(status_path, {"run_id": run_id, "status": "running"})
    with (output_dir / "training.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
            try:
                yield
            except BaseException as error:
                traceback.print_exc()
                write_json(
                    status_path,
                    {
                        "run_id": run_id,
                        "status": "failed",
                        "error": str(error),
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
                raise
            else:
                write_json(
                    status_path,
                    {
                        "run_id": run_id,
                        "status": "completed",
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                    },
                )


def compare_runs(root: Path) -> dict:
    runs = []
    for summary_path in sorted(root.rglob("comparison.json")):
        directory = summary_path.parent
        status = json.loads((directory / "status.json").read_text())
        if status["status"] != "completed":
            continue
        config = json.loads((directory / "run_config.json").read_text())
        summary = json.loads(summary_path.read_text())
        # Scores from different dev sets or scorers must not share a leaderboard.
        datasets = config.get("datasets", {})
        reference = datasets.get("reference_file", datasets.get("dev_file", {})).get("sha256")
        scorer = config.get("official_scorer", {})
        group = json.dumps({"reference": reference, "scorer": scorer}, sort_keys=True)
        for decode, scores in summary["decoders"].items():
            runs.append(
                {
                    "run_id": config["run_id"],
                    "path": str(directory),
                    "decode": decode,
                    "metrics": scores,
                    "config": config,
                    "comparison_group": group,
                }
            )
    groups = {}
    for row in runs:
        groups.setdefault(row["comparison_group"], []).append(row)
    winners = {}
    for group, rows in groups.items():
        winners[group] = {}
        for metric in METRICS:
            valid = [r for r in rows if r["metrics"].get(metric) is not None]
            if valid:
                best = max(r["metrics"][metric] for r in valid)
                winners[group][metric] = [
                    {"run_id": r["run_id"], "decode": r["decode"], "value": best}
                    for r in valid
                    if r["metrics"][metric] == best
                ]
    return {"runs": runs, "winners_by_reference_and_scorer": winners}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare completed runs and decoding variants.")
    parser.add_argument("--root", type=Path, default=Path("results/experiments"))
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    report = compare_runs(args.root)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.json_output, report)
    print("run_id\tdecode\tWeighted F1\tSoftCons\tHardCons")
    previous = None
    for row in report["runs"]:
        values = [row["metrics"].get(metric) for metric in METRICS]
        formatted = ["N/A" if value is None else f"{value:.6f}" for value in values]
        print("\t".join([row["run_id"], row["decode"], *formatted]))
        config = row["config"]
        if previous is not None and previous["run_id"] != config["run_id"]:
            ignored = {"run_id", "started_at", "output_dir", "checkpoint_location"}
            changed = {
                key: {"before": previous.get(key), "after": config.get(key)}
                for key in sorted((set(previous) | set(config)) - ignored)
                if previous.get(key) != config.get(key)
            }
            print(
                "Configuration changes from preceding run: " + json.dumps(changed, sort_keys=True)
            )
        previous = config
    print("Winners (separate groups for different references/scorers):")
    for group, winners in report["winners_by_reference_and_scorer"].items():
        identity = json.loads(group)
        print(f"Development/reference SHA256: {identity['reference']}")
        print(json.dumps(winners, indent=2))


if __name__ == "__main__":
    main()
