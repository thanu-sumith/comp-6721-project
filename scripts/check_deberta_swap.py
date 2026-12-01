"""Evaluate answer-order sensitivity using a completed DeBERTa run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baseline import load_data, saved_split
from src.deberta import CLASS_NAMES, PairDataset, atomic_json, tokenize_rows
from src.embeddings import validate_predictions
from src.experiment import pred_path, save_predictions
from src.metrics import summarize
from src.models import SWAP_PERM


def score_order(probabilities, labels):
    predictions = probabilities.argmax(axis=1)
    matrix = np.bincount(3 * labels + predictions, minlength=9).reshape(3, 3)
    return {
        **summarize(labels, probabilities),
        "confusion_matrix": matrix.tolist(),
        "predicted_counts": matrix.sum(axis=0).tolist(),
        "recall": (matrix.diagonal() / matrix.sum(axis=1)).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/deberta_v3_xsmall")
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    report_path = args.run / "metrics/answer_order.json"
    if report_path.exists():
        raise FileExistsError(report_path)

    run = json.loads((args.run / "metrics/validation.json").read_text())
    if run["status"] != "complete" or run["pilot"] or run["class_order"] != CLASS_NAMES:
        raise ValueError("Expected a completed full run with the project label order")
    for name in ("manifest.json", "split_ids.csv"):
        if hashlib.sha256((args.splits / name).read_bytes()).hexdigest() != run["split_files_sha256"][name]:
            raise ValueError(f"Split file changed: {name}")
    data, fingerprint = load_data(args.data)
    if fingerprint != run["dataset_sha256"]:
        raise ValueError("Dataset differs from the completed run")
    split = saved_split(data, fingerprint, args.splits)
    validation = data.loc[split == "validation"]
    if len(validation) != run["validation_rows"]:
        raise ValueError("Expected the full validation partition")
    ids, labels = validation.id.to_numpy(), validation.label.to_numpy()
    original_path = args.run / run["predictions"]
    if hashlib.sha256(original_path.read_bytes()).hexdigest() != run["predictions_sha256"]:
        raise ValueError("Original prediction file differs from the completed run")
    with np.load(original_path, allow_pickle=False) as archive:
        original = archive["probs"]
        validate_predictions(archive["ids"], original, archive["y"], ids, labels)

    model_path = args.run / "model"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False
    ).to(device=args.device, dtype=torch.float32).eval()
    if list(model.config.id2label.values()) != CLASS_NAMES:
        raise ValueError("Unexpected classifier label order")
    config = {k: run[k] for k in ("model", "revision", "policy", "dataset_sha256",
                                 "split_files_sha256", "max_length", "prompt_cap")}
    # Confirm that the saved model and tokenizer reproduce the original orientation.
    cache = ROOT / "data/cache/deberta_tokens"
    replay_rows = min(32, len(validation))
    replay_ids, replay_mask, _, _, _ = tokenize_rows(
        validation.iloc[:replay_rows], tokenizer, cache, {**config, "answer_order": "original_replay"}
    )

    def predict(tokens, mask, y, log=False):
        loader = DataLoader(PairDataset(tokens, mask, y), batch_size=args.batch_size)
        probabilities = []
        with torch.inference_mode():
            for step, batch in enumerate(loader, start=1):
                inputs = {k: batch[k].to(args.device) for k in ("input_ids", "attention_mask")}
                probabilities.append(model(**inputs).logits.softmax(-1).cpu().numpy())
                if log and (step == 1 or step % 100 == 0 or step == len(loader)):
                    print(f"Scored {min(step * args.batch_size, len(y)):,}/{len(y):,} swapped examples", flush=True)
        return np.concatenate(probabilities)

    replay = predict(replay_ids, replay_mask, labels[:replay_rows])
    np.testing.assert_allclose(replay, original[:replay_rows], atol=3e-5, rtol=0)
    print(f"Verified original predictions on {replay_rows} examples", flush=True)

    swapped = validation.rename(columns={"response_a_text": "response_b_text",
                                         "response_b_text": "response_a_text"})
    tokens, mask, _, _, _ = tokenize_rows(
        swapped, tokenizer, cache, {**config, "answer_order": "swapped"}
    )
    swapped_order = predict(tokens, mask, labels, log=True)
    swapped_back = swapped_order[:, SWAP_PERM]
    averaged = (original + swapped_back) / 2
    validate_predictions(ids, swapped_back, labels, ids, labels)
    validate_predictions(ids, averaged, labels, ids, labels)
    averaged_path = pred_path(args.run, "deberta", f"v3xsmall_len{run['max_length']}_swapavg", run["seed"])
    if averaged_path.exists():
        raise FileExistsError(averaged_path)
    save_predictions(averaged_path, ids, averaged, labels)
    report = {
        "class_order": CLASS_NAMES,
        "validation_rows": len(labels),
        "dataset_sha256": fingerprint,
        "split_files_sha256": run["split_files_sha256"],
        "original_replay_rows": replay_rows,
        "original_replay_max_probability_difference": float(np.abs(replay - original[:replay_rows]).max()),
        "original_order": score_order(original, labels),
        "swapped_order_mapped_back": score_order(swapped_back, labels),
        "swap_averaged": score_order(averaged, labels),
        "swap_flip_rate": float(np.mean(original.argmax(1) != swapped_back.argmax(1))),
        "swapped_order_top_counts_before_mapping": np.bincount(swapped_order.argmax(1), minlength=3).tolist(),
        "averaged_predictions": str(averaged_path.relative_to(args.run)),
    }
    atomic_json(report_path, report)
    print(f"Saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
