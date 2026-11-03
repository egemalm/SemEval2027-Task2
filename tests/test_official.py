import itertools

import numpy as np
import pandas as pd
import pytest

from dico_nli.labels import LABELS
from dico_nli.metrics import score_predictions
from dico_nli.score import assert_metric_parity, run_official_scorer


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "gold.csv"
    path.write_text(
        "instance_id,pair_id,reverse_pair_id,label\n"
        "001,p,002,FORWARD_ENTAILMENT\n002,p,001,BACKWARD_ENTAILMENT\n"
        "003,q,004,EQUIVALENCE\n004,q,003,EQUIVALENCE\n005,n,,NEGATIVE_OTHER\n"
    )
    return path


def test_local_matches_actual_official_scorer(reference, tmp_path, official_scorer):
    # Exhaust all 4x4 assignments to each gold pair, plus random multi-pair errors.
    cases = [
        list(pair) + list(pair) + [negative]
        for pair in itertools.product(LABELS, repeat=2)
        for negative in LABELS
    ]
    cases += np.random.default_rng(7).choice(LABELS, (30, 5)).tolist()
    predictions = pd.DataFrame({"instance_id": ["001", "002", "003", "004", "005"]})
    path = tmp_path / "pred.csv"
    for labels in cases:
        predictions["label"] = labels
        # Submission row ordering must not affect metrics.
        shuffled = predictions.iloc[::-1]
        shuffled.to_csv(path, index=False)
        official = official_scorer(reference, path, write_outputs=False).to_dict()
        local = score_predictions(reference, shuffled)
        assert_metric_parity(local, official)
        assert local["reversible_pairs"] == official["consistency"]["reversible_pairs"] == 2


def test_official_cli_integration(reference, tmp_path, official_cache):
    # Deliberate gold-copy fixture: validates plumbing, not model quality.
    pred = pd.read_csv(reference, dtype=str)[["instance_id", "label"]]
    path = tmp_path / "pred.csv"
    pred.to_csv(path, index=False)
    report = run_official_scorer(official_cache, reference, path, tmp_path / "official")
    assert_metric_parity(score_predictions(reference, pred), report)
    assert (tmp_path / "official/scores.json").is_file()


@pytest.mark.parametrize(
    "label,soft,hard",
    [
        ("NEGATIVE_OTHER", 0.0, 0.0),
        ("EQUIVALENCE", 1.0, 0.5),
        ("FORWARD_ENTAILMENT", 0.0, 0.0),
    ],
)
def test_consistency_is_not_accuracy(reference, label, soft, hard):
    pred = pd.DataFrame({"instance_id": ["001", "002", "003", "004", "005"], "label": [label] * 5})
    scores = score_predictions(reference, pred)
    assert scores["soft_cons"] == soft
    assert scores["hard_cons"] == hard


@pytest.mark.parametrize(
    "bad_rows",
    [
        "a,p,a,EQUIVALENCE\n",  # self pair
        "a,p,b,EQUIVALENCE\nb,q,a,EQUIVALENCE\n",  # different source IDs
        "a,p,b,NEGATIVE_OTHER\nb,p,a,NEGATIVE_OTHER\n",  # no negative reversal
        "a,p,b,UNKNOWN\nb,p,a,EQUIVALENCE\n",  # unknown gold label
        "a,p,b,EQUIVALENCE\nb,p,,EQUIVALENCE\n",  # nonreciprocal
        "a,p,missing,EQUIVALENCE\n",  # missing reverse ID
        "a,p,b,FORWARD_ENTAILMENT\nb,p,a,FORWARD_ENTAILMENT\n",
        "a,p,b,EQUIVALENCE\na,p,b,EQUIVALENCE\nb,p,a,EQUIVALENCE\n",  # duplicate
        "a,p,,NEGATIVE_OTHER\n",  # no reversible pairs
    ],
)
def test_invalid_reference_agrees_with_official(tmp_path, bad_rows, official_scorer):
    reference = tmp_path / "bad.csv"
    reference.write_text("instance_id,pair_id,reverse_pair_id,label\n" + bad_rows)
    pred = pd.read_csv(reference, dtype=str).drop_duplicates("instance_id")[
        ["instance_id", "label"]
    ]
    pred["label"] = "EQUIVALENCE"
    pred_path = tmp_path / "pred.csv"
    pred.to_csv(pred_path, index=False)
    with pytest.raises(ValueError):
        score_predictions(reference, pred)
    from evaluation_functions.errors import ScoringError

    with pytest.raises(ScoringError):
        official_scorer(reference, pred_path, write_outputs=False)


@pytest.mark.parametrize("change", ["duplicate", "unknown", "extra", "blank", "columns"])
def test_invalid_submissions_rejected(reference, change):
    pred = pd.read_csv(reference, dtype=str)[["instance_id", "label"]]
    if change == "duplicate":
        pred.loc[1, "instance_id"] = "001"
    elif change == "unknown":
        pred.loc[0, "label"] = "NOT_A_LABEL"
    elif change == "extra":
        pred.loc[0, "instance_id"] = "extra"
    elif change == "blank":
        pred.loc[0, "instance_id"] = ""
    else:
        pred["confidence"] = 1.0
    with pytest.raises(ValueError):
        score_predictions(reference, pred)


def test_official_errors_are_logged(reference, tmp_path, official_cache):
    path = tmp_path / "bad-pred.csv"
    path.write_text("instance_id,label\n001,EQUIVALENCE\n")
    with pytest.raises(RuntimeError, match="Official scorer failed"):
        run_official_scorer(official_cache, reference, path, tmp_path / "scores")
    assert "SCORING_ERROR" in (tmp_path / "scores/scorer.log").read_text()


def test_official_release_random_prediction_parity(tmp_path, official_cache, official_scorer):
    reference = official_cache.parents[1] / "data/raw/dev/dico_nli_dev_track1_reference.csv"
    gold = pd.read_csv(reference, dtype=str, keep_default_na=False)
    pred = pd.DataFrame(
        {
            "instance_id": gold.instance_id,
            "label": np.random.default_rng(42).choice(LABELS, len(gold)),
        }
    )
    path = tmp_path / "random-plumbing-fixture.csv"
    pred.to_csv(path, index=False)
    official = official_scorer(reference, path, write_outputs=False).to_dict()
    local = score_predictions(reference, pred)
    assert_metric_parity(local, official)
    assert local["reversible_pairs"] == 277
