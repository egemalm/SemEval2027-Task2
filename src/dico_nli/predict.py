"""Create a valid DiCo-NLI submission from a saved model."""

from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import PairDataset, load_examples
from .labels import LABELS
from .train import build_predictions, predict_logits, select_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-length", type=int, help="Defaults to the checkpoint's training length."
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--decode", choices=("joint", "independent"), default="joint")
    return parser.parse_args()


def label_column_order(config) -> list[int]:
    """Read label semantics from the checkpoint instead of assuming column order."""
    mapping = {int(key): value for key, value in config.id2label.items()}
    if set(mapping) != set(range(len(LABELS))) or set(mapping.values()) != set(LABELS):
        raise ValueError("Checkpoint must have exactly the four named DiCo-NLI labels.")
    return [next(index for index, value in mapping.items() if value == label) for label in LABELS]


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers non-negative.")
    if args.max_length is not None and args.max_length < 1:
        raise ValueError("max-length must be positive.")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    set_seed(args.seed)
    device = select_device(args.device)
    frame = load_examples(args.input_file, ignore_labels=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    order = label_column_order(model.config)
    max_length = args.max_length or getattr(model.config, "dico_max_length", 128)
    dataset = PairDataset(frame, tokenizer, max_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    logits = predict_logits(model, loader, device)[:, order]
    predictions = build_predictions(frame, logits, args.decode)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_file, index=False, lineterminator="\n")
    print(f"Wrote {len(predictions)} predictions to {args.output_file}")


if __name__ == "__main__":
    main()
