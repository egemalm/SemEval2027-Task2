import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertTokenizerFast, DebertaV2Config, DebertaV2ForSequenceClassification

from dico_nli.experiments import compare_runs, create_run, file_provenance, run_logging, write_json
from dico_nli.labels import ID_TO_LABEL, LABEL_TO_ID
from dico_nli.predict import label_column_order
from dico_nli.train import score_dev, select_device, set_seed


def test_checkpoint_label_order():
    config = SimpleNamespace(id2label={3 - key: value for key, value in ID_TO_LABEL.items()})
    assert label_column_order(config) == [3, 2, 1, 0]
    with pytest.raises(ValueError, match="four named"):
        label_column_order(SimpleNamespace(id2label={0: "LABEL_0"}))


def test_missing_consistency_scores_are_not_zero():
    dev = pd.DataFrame({"instance_id": ["a"], "label": ["EQUIVALENCE"]})
    report = score_dev(dev, dev, None)
    assert report["weighted_f1"] == 1
    assert all(report[key] is None for key in ("soft_cons", "hard_cons", "mean3"))


def test_cpu_fallback_and_explicit_device_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert str(select_device("auto")) == "cpu"
    with pytest.raises(RuntimeError, match="not available"):
        select_device("cuda")


def test_seed_repeatability_on_cpu():
    set_seed(42, True)
    first = (np.random.random(3), torch.rand(3))
    set_seed(42, True)
    assert np.array_equal(first[0], np.random.random(3))
    assert torch.equal(first[1], torch.rand(3))
    set_seed(42)


def test_runs_cannot_overwrite_artifacts(tmp_path):
    run_id, path = create_run(tmp_path / "run")
    with run_logging(path, run_id):
        print("saved log")
    assert json.loads((path / "status.json").read_text())["status"] == "completed"
    with pytest.raises(FileExistsError):
        create_run(path)
    assert "saved log" in (path / "training.log").read_text()


def test_failed_runs_keep_error_log(tmp_path):
    run_id, path = create_run(tmp_path / "run")
    with pytest.raises(RuntimeError), run_logging(path, run_id):
        raise RuntimeError("deliberate fixture failure")
    assert json.loads((path / "status.json").read_text())["status"] == "failed"
    assert "deliberate fixture failure" in (path / "training.log").read_text()


def test_manifest_changes_are_detected(tmp_path):
    asset = tmp_path / "data.csv"
    asset.write_text("original")
    manifest = {
        "repository": "fixture",
        "revision": "test",
        "files": {"data.csv": file_provenance(asset)["sha256"]},
    }
    write_json(tmp_path / "provenance.json", manifest)
    assert file_provenance(asset)["source"]["revision"] == "test"
    asset.write_text("modified")
    with pytest.raises(ValueError, match="differs"):
        file_provenance(asset)


@pytest.fixture
def tiny_checkpoint(tmp_path):
    # Random tiny DeBERTa architecture: no pretrained weights, no Hub requests.
    path = tmp_path / "tiny-deberta"
    path.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", "c", "d"]
    (path / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    config = DebertaV2Config(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=24,
        max_position_embeddings=32,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
        position_biased_input=False,
        max_relative_positions=16,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    DebertaV2ForSequenceClassification(config).save_pretrained(path)
    return path


def test_cpu_training_reload_unlabeled_prediction_and_official_scores(
    tmp_path,
    tiny_checkpoint,
    official_cache,
):
    train_path, dev_path, reference_path = [
        tmp_path / name
        for name in (
            "train.csv",
            "dev.csv",
            "reference.csv",
        )
    ]
    train_path.write_text(
        "instance_id,pair_id,text1,text2,label\n"
        "t1,tp,a b,b,FORWARD_ENTAILMENT\nt2,tp,b,a b,BACKWARD_ENTAILMENT\n"
        "t3,tq,a c,c a,EQUIVALENCE\nt4,tq,c a,a c,EQUIVALENCE\n"
        "t5,tn,a d,c b,NEGATIVE_OTHER\n"
    )
    dev_path.write_text(
        "instance_id,pair_id,text1,text2,label\n"
        "001,dp,a,b,FORWARD_ENTAILMENT\n002,dp,b,a,BACKWARD_ENTAILMENT\n"
        "003,dq,c,d,EQUIVALENCE\n004,dq,d,c,EQUIVALENCE\n"
        "005,dn,a,c,NEGATIVE_OTHER\n"
    )
    dev = pd.read_csv(dev_path, dtype=str)
    reference = dev.assign(reverse_pair_id=["002", "001", "004", "003", ""])
    reference.to_csv(reference_path, index=False)
    run_dir = tmp_path / "experiments/run"
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
    }
    command = [
        sys.executable,
        "-m",
        "dico_nli.train",
        "--model-name",
        str(tiny_checkpoint),
        "--train-file",
        str(train_path),
        "--dev-file",
        str(dev_path),
        "--reference-file",
        str(reference_path),
        "--output-dir",
        str(run_dir),
        "--official-cache",
        str(official_cache),
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--patience",
        "1",
        "--batch-size",
        "2",
        "--max-length",
        "16",
        "--decode",
        "independent",
        "--selection-metric",
        "weighted_f1",
        "--deterministic",
    ]
    completed = subprocess.run(command, env=env, text=True, capture_output=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    config = json.loads((run_dir / "run_config.json").read_text())
    assert config["train_rows"] == config["dev_rows"] == 5
    assert config["git_commit"] and config["datasets"]["train_file"]["sha256"]
    assert config["resolved_model_revision"] and config["local_model_files"]
    assert (run_dir / "source.zip").is_file()
    assert json.loads((run_dir / "status.json").read_text())["status"] == "completed"
    comparison = json.loads((run_dir / "comparison.json").read_text())
    assert comparison["official_evaluated"]
    for strategy in ("joint", "independent"):
        assert (run_dir / f"official_{strategy}/scores.json").is_file()
        predictions = pd.read_csv(run_dir / f"predictions_dev_{strategy}.csv", dtype=str)
        assert predictions.columns.tolist() == ["instance_id", "label"]
        assert predictions.instance_id.tolist() == dev.instance_id.tolist()
    assert np.load(run_dir / "dev_logits.npy").shape == (5, 4)
    # Reloaded inference needs neither gold labels nor pair/reverse metadata.
    unlabeled = tmp_path / "unlabeled.csv"
    dev.drop(columns=["label", "pair_id"]).to_csv(unlabeled, index=False)
    output = tmp_path / "submission.csv"
    prediction_command = [
        sys.executable,
        "-m",
        "dico_nli.predict",
        "--model-dir",
        str(run_dir / "best_model"),
        "--input-file",
        str(unlabeled),
        "--output-file",
        str(output),
        "--device",
        "cpu",
    ]
    result = subprocess.run(prediction_command, env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    expected = pd.read_csv(run_dir / "predictions_dev_independent.csv", dtype=str)
    pd.testing.assert_frame_equal(pd.read_csv(output, dtype=str), expected)
    # Leaked columns, if supplied accidentally, cannot affect inference.
    dev.assign(label="DO_NOT_READ", reverse_pair_id="DO_NOT_READ").drop(columns="pair_id").to_csv(
        unlabeled, index=False
    )
    result = subprocess.run(prediction_command, env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    pd.testing.assert_frame_equal(pd.read_csv(output, dtype=str), expected)
    report = compare_runs(tmp_path / "experiments")
    assert len(report["runs"]) == 2
    assert report["winners_by_reference_and_scorer"]
    retry = subprocess.run(command, env=env, text=True, capture_output=True, timeout=60)
    assert retry.returncode != 0 and "FileExistsError" in retry.stderr


def test_comparison_groups_and_failed_run_exclusion(tmp_path):
    for index, (reference, status) in enumerate(
        [("a", "completed"), ("b", "completed"), ("a", "failed")]
    ):
        directory = tmp_path / str(index)
        directory.mkdir()
        write_json(
            directory / "run_config.json",
            {"run_id": str(index), "datasets": {"reference_file": {"sha256": reference}}},
        )
        write_json(directory / "status.json", {"status": status})
        write_json(
            directory / "comparison.json",
            {
                "decoders": {
                    "independent": {
                        "weighted_f1": index / 3,
                        "soft_cons": 0.0,
                        "hard_cons": 0.0,
                    }
                }
            },
        )
    report = compare_runs(tmp_path)
    assert len(report["runs"]) == len(report["winners_by_reference_and_scorer"]) == 2
