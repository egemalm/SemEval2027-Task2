import numpy as np
import pandas as pd
import pytest

from dico_nli.decode import decode_logits


def test_joint_decoder_repairs_inconsistent_independent_entailment_predictions() -> None:
    frame = pd.DataFrame(
        {
            "instance_id": ["first", "second"],
            "pair_id": ["pair-1", "pair-1"],
            "text1": ["a", "b"],
            "text2": ["b", "a"],
        }
    )
    logits = np.array(
        [
            [0.0, 4.0, 3.0, 0.0],
            [0.0, 6.0, 1.0, 0.0],
        ]
    )

    assert decode_logits(frame, logits, strategy="independent") == [
        "FORWARD_ENTAILMENT",
        "FORWARD_ENTAILMENT",
    ]
    assert decode_logits(frame, logits, strategy="joint") == [
        "BACKWARD_ENTAILMENT",
        "FORWARD_ENTAILMENT",
    ]


def test_joint_decoder_leaves_unpaired_rows_independent() -> None:
    frame = pd.DataFrame(
        {
            "instance_id": ["only"],
            "pair_id": ["incomplete"],
            "text1": ["a"],
            "text2": ["b"],
        }
    )
    logits = np.array([[0.0, 0.0, 0.0, 9.0]])

    assert decode_logits(frame, logits) == ["NEGATIVE_OTHER"]


@pytest.mark.parametrize(
    "winning,expected",
    [
        ([0, 0], ["EQUIVALENCE", "EQUIVALENCE"]),
        ([1, 2], ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"]),
        ([2, 1], ["BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT"]),
        ([3, 3], ["NEGATIVE_OTHER", "NEGATIVE_OTHER"]),
    ],
)
def test_all_joint_assignments_without_gold(winning, expected):
    frame = pd.DataFrame({"pair_id": ["p", "p"], "text1": ["a", "b"], "text2": ["b", "a"]})
    logits = np.zeros((2, 4))
    logits[np.arange(2), winning] = 10
    assert decode_logits(frame, logits) == expected


@pytest.mark.parametrize("pair_ids", [["p", "q"], ["", ""], [None, None]])
def test_missing_or_incomplete_pairs_stay_independent(pair_ids):
    frame = pd.DataFrame({"pair_id": pair_ids, "text1": ["a", "b"], "text2": ["b", "a"]})
    logits = np.array([[0.0, 4.0, 3.0, 0.0], [0.0, 6.0, 1.0, 0.0]])
    assert decode_logits(frame, logits) == decode_logits(frame, logits, strategy="independent")
    assert decode_logits(frame.drop(columns="pair_id"), logits) == ["FORWARD_ENTAILMENT"] * 2


def test_shared_pair_id_does_not_imply_reversed_texts():
    frame = pd.DataFrame({"pair_id": ["p", "p"], "text1": ["a", "c"], "text2": ["b", "d"]})
    logits = np.array([[0.0, 4.0, 3.0, 0.0], [0.0, 6.0, 1.0, 0.0]])
    assert decode_logits(frame, logits) == ["FORWARD_ENTAILMENT"] * 2


def test_nonfinite_logits_rejected():
    with pytest.raises(ValueError, match="finite"):
        decode_logits(pd.DataFrame({"instance_id": ["a"]}), np.array([[np.nan, 0, 0, 0]]))
