"""Screen a fixed Qwen3 binary entailment judge against saved direction logits.

Inference uses a pinned GGUF with llama-cpp-python 0.3.19. Fit examples supply
demonstrations only. All input phrases are scored, including singleton rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dico_nli.data import load_examples, validate_split_integrity
from dico_nli.decode import decode_logits
from dico_nli.experiments import (
    capture_environment,
    create_run,
    dataset_provenance,
    fingerprint,
    training_log,
    write_json,
)
from dico_nli.labels import LABEL_TO_ID, LABELS
from dico_nli.score import run_official_scorer

MODEL_REPO = "unsloth/Qwen3-8B-GGUF"
REVISION = "a6adef130ffb23ddaf1a62fec9dced968c9bc482"
MODEL_FILE = "Qwen3-8B-Q3_K_S.gguf"
MODEL_SHA = "d9ba948815c357eb7c2c6013ddc22085fb0b2d7802a4fab138ac155c14827f15"
OTHER = "NEGATIVE_OTHER"
MODES = ("independent", "joint")
SYSTEM = (
    "Classify pairs of short English phrases from captions or news headlines. "
    "Answer Yes if one phrase entails the other in either direction. "
    "Paraphrases and genuine generalization or specialization count. "
    "Answer No if neither meaning follows, including mere topical relatedness, "
    "incompatible descriptions, or different events. Ignore capitalization. "
    "Use the task examples as a guide. Reply with only Yes or No."
)
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def canonical(a, b):
    return tuple(sorted((a, b)))


def demonstrations(fit):
    """Fixed, fold-local selection: three distinct positives and three distinct negatives."""
    ranked = sorted(
        fit.itertuples(index=False),
        key=lambda r: hashlib.sha256(json.dumps([42, r.text1, r.text2]).encode()).digest(),
    )
    picked = []
    used = set()
    for label in (LABELS[0], OTHER, LABELS[1], OTHER, LABELS[2], OTHER):
        row = next(
            r for r in ranked if r.label == label and canonical(r.text1, r.text2) not in used
        )
        pair = canonical(row.text1, row.text2)
        used.add(pair)
        picked.append(
            {
                "fit_instance_id": row.instance_id,
                "pair": pair,
                "answer": "No" if label == OTHER else "Yes",
            }
        )
    return picked


def prompt_prefix(examples):
    lines = [f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nExamples:"]
    for item in examples:
        lines.append(f"{json.dumps(item['pair'], ensure_ascii=False)} -> {item['answer']}")
    lines.append("Does either phrase entail the other?\n")
    return "\n".join(lines)


def judge_phrases(frame, prefix, model_path, output, gpu_layers):
    from llama_cpp import Llama

    pairs = [canonical(a, b) for a, b in zip(frame.text1, frame.text2, strict=True)]
    unique = list(dict.fromkeys(pairs))
    answers = {}
    with closing(
        Llama(
            model_path=str(model_path),
            n_ctx=512,
            n_batch=256,
            n_threads=4,
            seed=42,
            n_gpu_layers=gpu_layers,
            verbose=False,
        )
    ) as model:
        yes, no = [model.tokenize(word.encode(), add_bos=False) for word in ("Yes", "No")]
        if len(yes) != 1 or len(no) != 1:
            raise ValueError("Expected single-token Yes and No answers.")
        previous = []
        with (output / "judge_pairs.jsonl").open("x", encoding="utf-8") as log:
            for i, pair in enumerate(unique, 1):
                prompt = (prefix + json.dumps(pair, ensure_ascii=False) + ASSISTANT).encode()
                tokens = model.tokenize(prompt, add_bos=False, special=True)
                if i == 1:
                    for word, answer in [(b"Yes", yes), (b"No", no)]:
                        if (
                            model.tokenize(prompt + word, add_bos=False, special=True)
                            != tokens + answer
                        ):
                            raise ValueError("Answer tokenization differs in the rendered prompt.")
                if len(tokens) > model.n_ctx():
                    raise ValueError("Prompt exceeds context length.")
                # Keep only the exact shared KV prefix. Evaluate the new suffix and
                # read the two raw next-token logits without sampling or generation.
                shared = model.longest_token_prefix(previous[:-1], tokens)
                model.n_tokens = shared
                model.eval(tokens[shared:])
                logits = model._ctx.get_logits()
                margin = float(logits[yes[0]]) - float(logits[no[0]])
                if not math.isfinite(margin):
                    raise ValueError("Non-finite judge logits.")
                answers[pair] = margin
                log.write(json.dumps({"texts": pair, "yes_minus_no": margin}) + "\n")
                log.flush()
                previous = tokens
                if i == 1 or i % 50 == 0 or i == len(unique):
                    print(f"Scored {i}/{len(unique)} distinct phrase pairs.", flush=True)
    return np.array([answers[p] for p in pairs])


def gated_labels(frame, logits, margins, mode):
    if len(margins) != len(frame) or not np.isfinite(margins).all():
        raise ValueError("Judge scores must be finite and aligned with every input row.")
    directions = logits.astype(np.float64, copy=True)
    directions[:, LABEL_TO_ID[OTHER]] = -1e30
    return np.where(margins > 0, decode_logits(frame, directions, strategy=mode), OTHER)


def run(args, output):
    split = "assessment" if args.fold is not None else "dev"
    model_file = args.model_file.resolve()
    config = {
        **capture_environment(output, torch.device("mps" if args.gpu_layers else "cpu")),
        "argv": sys.argv[1:],
        "run_id": output.name,
        "run_kind": "binary_judge_screen",
        "fold": args.fold,
        "model_name": MODEL_REPO,
        "resolved_model_revision": REVISION,
        "checkpoint": fingerprint(model_file),
        "seed": 42,
        "n_ctx": 512,
        "n_batch": 256,
        "n_threads": 4,
        "gpu_layers": args.gpu_layers,
        "machine": platform.machine(),
        "threshold_yes_minus_no": 0,
        "thinking": False,
        "label_order": LABELS,
        "policy": "Beat matched joint F1 on fold 0 to continue to folds 1/2 and then public dev.",
        "datasets": {
            k: dataset_provenance(v) for k, v in [("fit", args.fit), ("input", args.input_file)]
        },
        "external_resources": "Qwen3-8B pretrained instruction model, Unsloth Q3_K_S quantization.",
    }
    write_json(output / "run_config.json", config)
    if config["checkpoint"]["sha256"] != MODEL_SHA:
        raise ValueError("GGUF checksum mismatch.")
    fit = load_examples(args.fit, require_labels=True)
    frame = load_examples(args.input_file).drop(
        columns=["label", "reverse_pair_id"], errors="ignore"
    )
    write_json(output / "split_audit.json", validate_split_integrity(fit, frame))
    source = args.direction_run
    base = json.loads((source / "run_config.json").read_text())
    arr_path = (
        source / f"{split}_logits.npy" if split == "assessment" else source / "dev_logits.npy"
    )
    arrays = fingerprint(arr_path)
    if base["label_order"] != list(LABELS):
        raise ValueError("Direction model label order differs.")
    if split == "assessment":
        manifest = json.loads(args.manifest.read_text())
        config["partition_manifest"] = fingerprint(args.manifest)
        for name, path in [
            ("fit", args.fit),
            ("assessment", args.input_file),
            ("assessment_reference", args.reference),
        ]:
            if (
                path
                and fingerprint(path)["sha256"]
                != manifest["files_sha256"][f"fold_{args.fold}/{name}.csv"]
            ):
                raise ValueError(f"Wrong frozen fold {name} file.")
        assessed = json.loads((source / "assessment_config.json").read_text())
        expected_input = assessed["input"]["sha256"]
        if assessed["logits"]["sha256"] != arrays["sha256"]:
            raise ValueError("Archived logits checksum mismatch.")
    else:
        expected_input = base["datasets"]["dev"]["sha256"]
    if expected_input != config["datasets"]["input"]["sha256"] or (
        base["datasets"]["train"]["sha256"] != config["datasets"]["fit"]["sha256"]
    ):
        raise ValueError("Saved checkpoint data differ from requested split.")
    config["direction_config"] = fingerprint(source / "run_config.json")
    config["direction_logits"] = arrays
    logits = np.load(arr_path, allow_pickle=False)
    baselines = {}
    for mode in MODES:
        labels = decode_logits(frame, logits, strategy=mode)
        baseline = pd.DataFrame({"instance_id": frame.instance_id, "label": labels})
        saved = pd.read_csv(
            source / f"predictions_{split}_{mode}.csv", dtype=str, keep_default_na=False
        )
        if not baseline.equals(saved):
            raise ValueError(f"Saved {mode} direction predictions or ID order do not reproduce.")
        baselines[mode] = baseline
    examples = demonstrations(fit)
    prefix = prompt_prefix(examples)
    config["demonstrations"] = examples
    config["prompt_prefix"] = prefix
    config["prompt_suffix"] = ASSISTANT
    if args.reference:
        config["datasets"]["reference"] = dataset_provenance(args.reference)
        config["official_scorer"] = json.loads((args.cache / "provenance.json").read_text())
    write_json(output / "run_config.json", config)
    margins = judge_phrases(frame, prefix, model_file, output, args.gpu_layers)
    np.save(output / "judge_margins.npy", margins)
    for mode in MODES:
        labels = gated_labels(frame, logits, margins, mode)
        pd.DataFrame({"instance_id": frame.instance_id, "label": labels}).to_csv(
            output / f"predictions_{mode}.csv", index=False
        )
    if not args.reference:
        return
    reference = pd.read_csv(args.reference, dtype=str, keep_default_na=False).set_index(
        "instance_id"
    )
    gold = reference.loc[frame.instance_id, "label"].to_numpy()
    summary = {}
    for mode in MODES:
        path = output / f"predictions_{mode}.csv"
        baseline_path = source / f"predictions_{split}_{mode}.csv"
        old = run_official_scorer(
            args.cache, args.reference, baseline_path, output / f"baseline_{mode}"
        )
        new = run_official_scorer(args.cache, args.reference, path, output / f"official_{mode}")
        before = baselines[mode].label.to_numpy()
        after = pd.read_csv(path, dtype=str).label.to_numpy()
        positive = gold != OTHER
        metrics = ("weighted_f1", "soft_cons", "hard_cons")
        summary[mode] = {
            "baseline": {k: old[k] for k in metrics},
            "candidate": {k: new[k] for k in metrics},
            "genuine_relations_recovered": int(
                (positive & (before == OTHER) & (after != OTHER)).sum()
            ),
            "genuine_relations_lost": int((positive & (before != OTHER) & (after == OTHER)).sum()),
            "true_other_recovered": int((~positive & (before != OTHER) & (after == OTHER)).sum()),
            "true_other_lost": int((~positive & (before == OTHER) & (after != OTHER)).sum()),
            "rows_corrected": int(((before != gold) & (after == gold)).sum()),
            "rows_damaged": int(((before == gold) & (after != gold)).sum()),
        }
    write_json(output / "comparison.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--direction-run", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--model-file", type=Path, default=Path("models") / MODEL_FILE)
    parser.add_argument("--gpu-layers", type=int, default=-1)
    parser.add_argument("--cache", type=Path, default=Path(".cache/official_dico_nli"))
    parser.add_argument("--results", type=Path, default=Path("results/experiments"))
    args = parser.parse_args()
    if (args.fold is None) != (args.manifest is None):
        parser.error("Pass --fold and --manifest together for an outer assessment.")
    output = create_run(args.results)
    print(f"Run: {output}", flush=True)
    started = time.monotonic()
    with training_log(output):
        write_json(output / "status.json", {"status": "running"})
        try:
            run(args, output)
        except BaseException as error:
            import traceback

            traceback.print_exc()
            write_json(output / "status.json", {"status": "failed", "error": str(error)})
            raise
        write_json(
            output / "status.json", {"status": "completed", "seconds": time.monotonic() - started}
        )


if __name__ == "__main__":
    main()
