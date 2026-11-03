import pandas as pd
import pytest

from dico_nli.data import load_examples, validate_split_integrity
from dico_nli.labels import ID_TO_LABEL, LABEL_TO_ID, LABELS, reverse_label
from dico_nli.metrics import validate_dev_reference


def test_ids_and_numeric_phrases_remain_strings(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("instance_id,text1,text2\n001,1,2\n002,NA,1\n")
    frame = load_examples(path)
    assert frame.instance_id.tolist() == ["001", "002"]
    assert frame.text1.tolist() == ["1", "NA"]
    assert "label" not in frame


@pytest.mark.parametrize(
    "rows,match",
    [
        ("a,a,b\na,b,a\n", "duplicate"),
        ("a, ,b\n", "blank"),
        ("a b,a,b\n", "whitespace"),
    ],
)
def test_invalid_examples(tmp_path, rows, match):
    path = tmp_path / "input.csv"
    path.write_text("instance_id,text1,text2\n" + rows)
    with pytest.raises(ValueError, match=match):
        load_examples(path)


def test_prediction_ignores_labels_and_reverse_metadata(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("instance_id,text1,text2,label,reverse_pair_id\n001,a,b,BAD,secret\n")
    assert load_examples(path, ignore_labels=True).columns.tolist() == [
        "instance_id",
        "text1",
        "text2",
    ]
    with pytest.raises(ValueError, match="unknown labels"):
        load_examples(path, require_labels=True)


def test_partial_labels_rejected(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("instance_id,text1,text2,label\na,a,b,EQUIVALENCE\nb,b,a,\n")
    with pytest.raises(ValueError, match="partially"):
        load_examples(path)


def test_label_mapping_and_reversal():
    assert len(LABELS) == 4
    for label in LABELS:
        assert ID_TO_LABEL[LABEL_TO_ID[label]] == label
    assert reverse_label("EQUIVALENCE") == "EQUIVALENCE"
    assert reverse_label("FORWARD_ENTAILMENT") == "BACKWARD_ENTAILMENT"
    assert reverse_label("BACKWARD_ENTAILMENT") == "FORWARD_ENTAILMENT"
    with pytest.raises(ValueError):
        reverse_label("NEGATIVE_OTHER")


@pytest.mark.parametrize("column", ["instance_id", "pair_id"])
def test_shared_source_or_instance_is_blocked(column):
    train = pd.DataFrame({"instance_id": ["a"], "pair_id": ["p"], "text1": ["a"], "text2": ["b"]})
    dev = pd.DataFrame({"instance_id": ["b"], "pair_id": ["q"], "text1": ["b"], "text2": ["a"]})
    dev[column] = train[column]
    with pytest.raises(ValueError, match="Train/dev leakage"):
        validate_split_integrity(train, dev)


def test_reversed_text_overlap_reported_without_mutating_split():
    train = pd.DataFrame({"instance_id": ["a"], "pair_id": ["p"], "text1": [" A "], "text2": ["b"]})
    dev = pd.DataFrame({"instance_id": ["b"], "pair_id": ["q"], "text1": ["B"], "text2": ["a"]})
    report = validate_split_integrity(train, dev)
    assert report["normalized_text_pair_overlap_count"] == 1
    assert len(train) == len(dev) == 1


def test_reference_must_match_dev_labels(tmp_path):
    dev = pd.DataFrame({"instance_id": ["a", "b"], "label": ["EQUIVALENCE"] * 2})
    ref = tmp_path / "reference.csv"
    ref.write_text(
        "instance_id,pair_id,reverse_pair_id,label\n"
        "a,p,b,FORWARD_ENTAILMENT\nb,p,a,BACKWARD_ENTAILMENT\n"
    )
    with pytest.raises(ValueError, match="disagrees on label"):
        validate_dev_reference(dev, ref)


def test_official_split_integrity(official_cache):
    root = official_cache.parents[1] / "data/raw"
    train = load_examples(
        root / "train/dico_nli_train_track1_participant_labeled.csv", require_labels=True
    )
    dev = load_examples(
        root / "dev/dico_nli_dev_track1_participant_labeled.csv", require_labels=True
    )
    report = validate_split_integrity(train, dev)
    assert (len(train), len(dev)) == (3042, 660)
    # Confirmed overlap in the pinned organizer release, not introduced by training.
    assert report["normalized_text_pair_overlap_count"] == 7
    validate_dev_reference(dev, root / "dev/dico_nli_dev_track1_reference.csv")
