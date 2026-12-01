"""Offline CPU checks of research tooling, using synthetic data and tiny random models."""

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import (
    AutoModelForSequenceClassification,
    BertConfig,
    BertForSequenceClassification,
    DebertaV2Config,
    DebertaV2ForSequenceClassification,
)

from dico_nli.compare import compare_grouped_runs, compare_runs
from dico_nli.experiments import capture_environment
from dico_nli.labels import ID_TO_LABEL, LABELS
from dico_nli.train import load_task_model
from dico_nli.validation import grouped_partitions, prepare_validation, source_components

REPO = Path(__file__).resolve().parents[1]


def script(name):
    # Scripts are CLI entry points, not a second installed Python package.
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


@pytest.mark.parametrize(
    "config_type,model_type",
    [
        (BertConfig, BertForSequenceClassification),
        (DebertaV2Config, DebertaV2ForSequenceClassification),
    ],
)
def test_nli_head_reset_retains_encoder_and_roundtrips(tmp_path, config_type, model_type):
    source = tmp_path / "three_labels"
    original = model_type(
        config_type(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_labels=3,
            id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
        )
    )
    original.save_pretrained(source)
    with pytest.raises(RuntimeError):
        load_task_model(str(source), "main")  # Never silently ignore mismatched heads.
    adapted = load_task_model(str(source), "main", reset_classifier=True)
    assert adapted.config.id2label == ID_TO_LABEL
    assert adapted.classifier.out_features == 4
    for name, value in original.base_model.state_dict().items():
        assert torch.equal(adapted.base_model.state_dict()[name], value), name
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.ones((1, 4))}
    loss = adapted(**batch, labels=torch.tensor([3])).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert adapted.classifier.weight.grad is not None
    destination = tmp_path / "four_labels"
    adapted.save_pretrained(destination)
    loaded = AutoModelForSequenceClassification.from_pretrained(destination)
    loaded.eval()
    adapted.eval()
    assert torch.allclose(loaded(**batch).logits, adapted(**batch).logits)


def test_source_grouping_covers_reversal_translation_and_duplicate_chains():
    frame = pd.DataFrame(
        [
            ["a", "en", "en", "The red cat!", "small animal"],
            ["a", "es", "es", "el gato rojo", "animal pequeño"],
            ["b", "en", "en", "SMALL animal", "the red cat"],
            ["c", "en", "en", "the red cats", "small animals"],
            ["d", "en", "en", "unrelated", "different"],
            ["e", "eu", "eu", "the red cat", "small animal"],
        ],
        columns=["pair_id", "text1_lang", "text2_lang", "text1", "text2"],
    )
    groups, audit = source_components(frame, 0.92)
    assert len(set(groups[:4])) == 1
    assert len(set(groups)) == 3
    assert len(audit["normalized_exact_duplicates"]) == 1
    assert audit["near_duplicate_candidates"]
    permuted = frame.sample(frac=1, random_state=2)
    reordered, _ = source_components(permuted, 0.92)
    assert dict(zip(permuted.index, reordered, strict=True)) == dict(enumerate(groups))
    with pytest.raises(ValueError, match="pair_id"):
        source_components(frame.drop(columns="pair_id"))


def synthetic_reference(prefix, count=120):
    records = []
    for i in range(count):
        source = f"{prefix}{i:03d}"
        base = {"pair_id": source, "text1_lang": "en", "text2_lang": "en"}
        if i % 3 == 0:
            records.append(
                {
                    **base,
                    "instance_id": source + "a",
                    "reverse_pair_id": "",
                    "text1": f"{source} fish",
                    "text2": f"{source} tree",
                    "label": "NEGATIVE_OTHER",
                }
            )
        else:
            labels = ["EQUIVALENCE"] * 2 if i % 3 == 1 else list(LABELS[1:3])
            for direction, label in enumerate(labels):
                sides = [f"{source} cat", f"{source} animal"]
                if direction:
                    sides.reverse()
                records.append(
                    {
                        **base,
                        "instance_id": source + str(direction),
                        "reverse_pair_id": source + str(1 - direction),
                        "text1": sides[0],
                        "text2": sides[1],
                        "label": label,
                    }
                )
    return pd.DataFrame(records)


def test_nested_partitions_disjoint_complete_deterministic_and_holdout_exclusions():
    frame = synthetic_reference("s")
    groups = frame.pair_id.to_numpy()
    excluded = set(groups[:20])
    a = grouped_partitions(frame, groups, excluded_holdout_groups=excluded)
    b = grouped_partitions(frame, groups, excluded_holdout_groups=excluded)
    holdout, folds, confirmation = a
    assert np.array_equal(holdout, b[0])
    assert not set(groups[holdout]) & excluded
    assessment = []
    for i, fold in enumerate(folds):
        for name, rows in fold.items():
            assert np.array_equal(rows, b[1][i][name])
        sets = [set(groups[rows]) for rows in (*fold.values(), holdout)]
        assert sum(map(len, sets)) == len(set.union(*sets))
        assert sum(len(rows) for rows in (*fold.values(), holdout)) == len(frame)
        assessment.extend(fold["assessment"])
    assert sorted(assessment + holdout.tolist()) == list(range(len(frame)))
    assert len(set(assessment)) == len(assessment)
    assert not set(groups[confirmation["fit"]]) & set(groups[confirmation["selection"]])


def test_prepare_partitions_and_colab_plan_never_score_holdout(
    tmp_path, monkeypatch, official_cache
):
    train, dev = synthetic_reference("t"), synthetic_reference("dev", 12)
    reference_path, train_path, dev_path = (
        tmp_path / n for n in ("reference.csv", "train.csv", "dev.csv")
    )
    train.to_csv(reference_path, index=False)
    train.drop(columns="reverse_pair_id").to_csv(train_path, index=False)
    dev.drop(columns="reverse_pair_id").to_csv(dev_path, index=False)
    partitions = prepare_validation(
        Namespace(
            train_file=train_path,
            train_reference=reference_path,
            dev_file=dev_path,
            output_dir=tmp_path / "partitions",
            seed=2027,
            folds=3,
            holdout_fraction=0.2,
            selection_fraction=0.2,
            near_threshold=1.0,
        )
    )
    runner = script("run_grouped_experiment")
    manifest = runner.verify_partitions(partitions)
    assert "label" not in pd.read_csv(partitions / manifest["holdout"]["holdout"])
    output = runner.run(
        Namespace(
            partitions=partitions,
            recipes=REPO / "configs/research.json",
            recipe="nli_none",
            seed=42,
            execute=False,
            output_dir=tmp_path / "runs",
            official_cache=tmp_path / "cache",
        )
    )
    commands = json.loads((output / "commands.json").read_text())["training"]
    assert len(commands) == 3
    for command in commands:
        assert "--reset-classifier" in command and "cuda" in command
        assert not any("reserved" in arg or "assessment" in arg for arg in command)
    assert json.loads((output / "status.json").read_text())["status"] == "planned"
    assert not list(output.rglob("best_model"))

    # Exercise orchestration with constant synthetic logits, not a model experiment.
    # Only the runner's training/inference subprocesses are stubbed. The organizer
    # scorer still executes normally on CPU; it never sees the reserved holdout.
    calls = []

    def fake_subprocess(command, **kwargs):
        calls.append(command)
        if "dico_nli.train" in command:
            parent = Path(command[command.index("--output-dir") + 1]) / "synthetic-child"
            parent.mkdir(parents=True)
            (parent / "run_config.json").write_text('{"synthetic_stub": true}')
        elif "dico_nli.predict" in command:
            inputs = pd.read_csv(command[command.index("--input-file") + 1], dtype=str)
            assert "label" not in inputs and "reverse_pair_id" not in inputs
            logits = np.tile([1.0, 0, 0, 0], (len(inputs), 1))
            np.save(command[command.index("--logits-file") + 1], logits)
            pd.DataFrame({"instance_id": inputs.instance_id, "label": "EQUIVALENCE"}).to_csv(
                command[command.index("--output-file") + 1], index=False
            )
        else:
            assert "dico_nli.compare" in command and "--grouped" in command

    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=fake_subprocess))
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        runner,
        "capture_environment",
        lambda path, device: capture_environment(path, torch.device("cpu")),
    )
    actual = runner.run(
        Namespace(
            partitions=partitions,
            recipes=REPO / "configs/research.json",
            recipe="nli_none",
            seed=42,
            execute=True,
            output_dir=tmp_path / "stub_suites",
            official_cache=official_cache,
        )
    )
    assert len([cmd for cmd in calls if "dico_nli.predict" in cmd]) == 3
    assert not any("reserved" in arg for cmd in calls for arg in cmd)
    table = compare_grouped_runs(actual.parent)
    assert len(table) == 2 and set(table.evaluation) == {"outer_out_of_fold"}
    summary = json.loads((actual / "assessment_summary.json").read_text())
    assert summary["pooled_official"]["independent"]["soft_cons"] == 1.0
    assignments = pd.read_csv(partitions / "assignments.csv", dtype=str)
    expected = assignments.loc[assignments.reservation.eq("search"), "instance_id"].tolist()
    for decode in ("independent", "joint"):
        prediction = pd.read_csv(actual / f"out_of_fold/predictions_{decode}.csv", dtype=str)
        assert prediction.instance_id.tolist() == expected
    (partitions / manifest["folds"][0]["fit"]).write_text("tampered")
    with pytest.raises(ValueError, match="modified"):
        runner.verify_partitions(partitions)


def test_archived_comparison_is_explicit_and_manifest_verified(tmp_path):
    root = REPO / "docs/experiments"
    assert compare_runs(root).empty
    archived = compare_runs(root, archived=True)
    assert len(archived) == 4
    assert set(archived.evidence) == {"archived_partial"}
    (tmp_path / "manifest.json").write_text(json.dumps({"fake": "bad"}))
    (tmp_path / "fake").write_text("changed")
    with pytest.raises(ValueError, match="manifest"):
        compare_runs(tmp_path, archived=True)


def test_fixed_aggregation_is_stable_and_has_no_gold_dependency():
    ensemble = script("evaluate_fixed_ensembles")
    a = np.array([[1000.0, 0, -1000, 2], [0, 1, 2, 3]])
    b = np.array([[0.0, 999, -1000, 2], [3, 2, 1, 0]])
    assert np.array_equal(ensemble.aggregate_logits([a, b], "mean_logits"), (a + b) / 2)
    pooled = ensemble.aggregate_logits([a, b], "mean_probabilities")
    assert np.isfinite(pooled).all()
    assert np.allclose(np.exp(pooled).sum(axis=1), 1)
    assert np.allclose(np.exp(pooled[0, :2]), [0.5, 0.5])
    assert np.allclose(pooled, ensemble.aggregate_logits([a + 10, b - 17], "mean_probabilities"))
    with pytest.raises(ValueError, match="Nonfinite"):
        ensemble.aggregate_logits([a * np.nan, b], "mean_logits")


def test_cluster_bootstrap_preserves_pairs_and_negative_metric_semantics():
    ensemble = script("evaluate_fixed_ensembles")
    reference = synthetic_reference("s", 30)
    gold = reference.label.tolist()
    same = ensemble.paired_intervals(reference, gold, gold, draws=100)
    assert all(value == [0, 0] for value in same["delta_percentage_points_95_percentile"].values())
    all_negative = ["NEGATIVE_OTHER"] * len(gold)
    differences = ensemble.paired_intervals(reference, all_negative, gold, draws=100)
    for metric in ("soft_cons", "hard_cons"):
        assert differences["delta_percentage_points_95_percentile"][metric] == [100, 100]


def test_outer_ensemble_uses_matching_fold_logits_and_search_ids_only(tmp_path, official_cache):
    """Synthetic postprocessing smoke test; the holdout consists of a sentinel ID only."""
    ens = script("evaluate_grouped_ensemble")
    parts = tmp_path / "parts"
    parts.mkdir()
    references = [synthetic_reference(f"fold{f}", 3) for f in range(2)]
    members = [tmp_path / name for name in ("base_none", "base_balanced")]
    specs, hashes, assignments = [], {}, []
    for f, ref in enumerate(references):
        directory = parts / f"fold_{f}"
        directory.mkdir()
        spec = {
            role: f"fold_{f}/{role}.csv"
            for role in ("fit", "selection", "assessment", "assessment_reference")
        }
        for role, data in [
            ("fit", references[1 - f]),
            ("selection", synthetic_reference(f"inner{f}", 3)),
            ("assessment", ref.drop(columns=["label", "reverse_pair_id"])),
            ("assessment_reference", ref),
        ]:
            path = parts / spec[role]
            data.to_csv(path, index=False)
            hashes[spec[role]] = ens.fingerprint(path)["sha256"]
        specs.append(spec)
        assignments.extend(
            {"instance_id": iid, "reservation": "search", f"fold_{f}": "assessment"}
            for iid in ref.instance_id
        )
    assignments.append({"instance_id": "reserved", "reservation": "holdout"})
    pd.DataFrame(assignments).to_csv(parts / "assignments.csv", index=False)
    hashes["assignments.csv"] = ens.fingerprint(parts / "assignments.csv")["sha256"]
    manifest = {"folds": specs, "files_sha256": hashes}
    manifest_path = parts / "partition_manifest.json"
    ens.write_json(manifest_path, manifest)
    scorers = {
        p.name: ens.fingerprint(p)["sha256"]
        for p in (official_cache / "evaluation_functions").glob("*.py")
    }
    for j, suite in enumerate(members):
        suite.mkdir()
        settings = dict(
            model_name="synthetic",
            model_revision="synthetic",
            reset_classifier=False,
            class_weight=("none", "balanced")[j],
        )
        config = {
            "seed": 42,
            "recipe": suite.name,
            "run_kind": "grouped_cv_suite",
            "partition_manifest": ens.fingerprint(manifest_path),
            "settings": settings,
        }
        ens.write_json(suite / "run_config.json", config)
        ens.write_json(suite / "status.json", {"status": "completed"})
        for f, ref in enumerate(references):
            spec = specs[f]
            child = suite / f"fold_{f}" / "synthetic"
            child.mkdir(parents=True)
            ens.write_json(child / "status.json", {"status": "completed"})
            path = child / "run_config.json"
            ens.write_json(
                path,
                {
                    **settings,
                    "seed": 42,
                    "label_order": list(LABELS),
                    "resolved_model_revision": "synthetic",
                    "checkpoint_location": "synthetic stub",
                    "official_scorer_files": scorers,
                    "datasets": {
                        "train": {"sha256": hashes[spec["fit"]]},
                        "dev": {"sha256": hashes[spec["selection"]]},
                    },
                },
            )
            logits = np.random.default_rng(10 * j + f).normal(size=(len(ref), 4))
            logits_path = child / "assessment_logits.npy"
            np.save(logits_path, logits)
            ens.write_json(
                child / "assessment_config.json",
                {
                    "checkpoint_run": ens.fingerprint(path),
                    "logits": ens.fingerprint(logits_path),
                    "input": ens.fingerprint(parts / spec["assessment"]),
                    "reference": ens.fingerprint(parts / spec["assessment_reference"]),
                },
            )
            frame = ens.load_examples(parts / spec["assessment"])
            for mode in ens.MODES:
                pd.DataFrame(
                    {
                        "instance_id": frame.instance_id,
                        "label": ens.decode_logits(frame, logits, strategy=mode),
                    }
                ).to_csv(child / f"predictions_assessment_{mode}.csv", index=False)
    ens.run(tmp_path, parts, members, official_cache)
    table = compare_grouped_runs(tmp_path / "experiments")
    assert len(table) == 4 and set(table.decode) == set(ens.MODES)
    for path in (tmp_path / "experiments").glob("*/out_of_fold/predictions_*.csv"):
        assert pd.read_csv(path).instance_id.tolist() == [
            x for ref in references for x in ref.instance_id
        ]
    path = next(members[1].glob("fold_0/*/assessment_logits.npy"))
    np.save(path, np.zeros((len(references[0]), 4)))
    with pytest.raises(ValueError, match="recorded hash"):
        ens.run(tmp_path, parts, members, official_cache)
    assert len(compare_grouped_runs(tmp_path / "experiments")) == 4
