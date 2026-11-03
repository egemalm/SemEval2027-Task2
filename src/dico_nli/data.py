"""CSV validation and PyTorch data handling for DiCo-NLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .labels import LABEL_TO_ID, LABELS

REQUIRED_INPUT_COLUMNS = ("instance_id", "text1", "text2")


def load_examples(
    path: str | Path, *, require_labels: bool = False, ignore_labels: bool = False
) -> pd.DataFrame:
    """Load and validate an organizer participant CSV without changing its row order."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    if require_labels and ignore_labels:
        raise ValueError("Cannot require and ignore labels at the same time.")
    frame = pd.read_csv(source, keep_default_na=False, dtype=str)
    if ignore_labels:
        frame = frame.drop(columns=["label", "reverse_pair_id"], errors="ignore")
    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{source} contains no instances.")
    if frame["instance_id"].duplicated().any():
        raise ValueError(f"{source} contains duplicate instance_id values.")
    if any(frame[column].str.strip().eq("").any() for column in REQUIRED_INPUT_COLUMNS):
        raise ValueError(f"{source} contains blank required input fields.")
    if frame["instance_id"].str.contains(r"\s").any():
        raise ValueError(f"{source} contains whitespace in instance_id values.")

    has_labels = "label" in frame.columns and frame["label"].ne("").all()
    if require_labels and not has_labels:
        raise ValueError(f"{source} must contain a non-empty label column.")
    if "label" in frame and frame["label"].ne("").any() and not has_labels:
        raise ValueError(f"{source} contains partially missing labels.")
    if has_labels:
        unknown = sorted(set(frame["label"]) - set(LABELS))
        if unknown:
            raise ValueError(f"{source} contains unknown labels: {unknown}")

    return frame


def validate_split_integrity(train: pd.DataFrame, dev: pd.DataFrame) -> dict[str, object]:
    """Reject shared source IDs; report text overlap without altering official splits."""
    for column in ("instance_id", "pair_id"):
        if column in train and column in dev:
            overlap = (set(train[column]) & set(dev[column])) - {""}
            if overlap:
                raise ValueError(f"Train/dev leakage: {len(overlap)} shared {column} values.")

    def text_pairs(frame):
        return [
            tuple(sorted((" ".join(a.casefold().split()), " ".join(b.casefold().split()))))
            for a, b in zip(frame["text1"], frame["text2"], strict=True)
        ]

    train_pairs, dev_pairs = text_pairs(train), text_pairs(dev)
    overlap = set(train_pairs) & set(dev_pairs)
    exact_train = {tuple(sorted(pair)) for pair in zip(train.text1, train.text2, strict=True)}
    exact_dev = {tuple(sorted(pair)) for pair in zip(dev.text1, dev.text2, strict=True)}
    report = {
        "train_rows": len(train),
        "dev_rows": len(dev),
        "source_pair_ids_checked": all(
            "pair_id" in frame and frame["pair_id"].str.strip().ne("").all()
            for frame in (train, dev)
        ),
        "exact_text_pair_overlap_count": len(exact_train & exact_dev),
        "normalized_text_pair_overlap_count": len(overlap),
        "normalized_text_pair_overlap": sorted(overlap),
    }
    for name, frame, pairs in (("train", train, train_pairs), ("dev", dev, dev_pairs)):
        mask = [pair in overlap for pair in pairs]
        report[f"{name}_overlap_rows"] = sum(mask)
        if "pair_id" in frame:
            report[f"{name}_overlap_source_pairs"] = int(frame.loc[mask, "pair_id"].nunique())
    return report


class PairDataset(Dataset[dict[str, torch.Tensor]]):
    """Tokenized ordered phrase pairs, retaining labels only when supplied."""

    def __init__(self, frame: pd.DataFrame, tokenizer, max_length: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.encodings = tokenizer(
            self.frame["text1"].tolist(),
            self.frame["text2"].tolist(),
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        self.labels = (
            torch.tensor([LABEL_TO_ID[label] for label in self.frame["label"]], dtype=torch.long)
            if "label" in self.frame.columns and self.frame["label"].ne("").all()
            else None
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {key: torch.tensor(values[index]) for key, values in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item
