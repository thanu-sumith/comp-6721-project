"""Validate and register validation probabilities produced elsewhere (e.g. Sumith's DeBERTa run).

Checks the file against the team's saved split, so a misaligned or wrong-partition file cannot
enter the results table:
  * keys ids, probs, y; probs shape (n, 3); rows non-negative and summing to 1
  * the ids are exactly the VALIDATION ids of data/splits/split_ids.csv (no train, no local test)
  * labels y agree with the labels in data/raw/train.csv when that file is available
Then copies it to results/predictions/<model>__<variant>__seed<k>__validation.npz and writes
results/metrics/<model>_<variant>_validation.json, which run_calibration.py, run_risk_coverage.py
and summarize_results.py pick up automatically.

Usage
  python scripts/ingest_predictions.py path/to/probs.npz --model deberta --variant swapaug --seed 42 \
      --base-model microsoft/deberta-v3-small --train-fraction 1.0 --notes "epochs=..., max_len=..."
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_predictions, pred_path, write_json  # noqa: E402
from src.metrics import bootstrap_log_loss_ci, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits", default=str(ROOT / "data/splits"))
    ap.add_argument("--data", default=str(ROOT / "data/raw/train.csv"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--base-model", default="")
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    ids, p, y = load_predictions(args.npz)
    split = pd.read_csv(Path(args.splits) / "split_ids.csv", dtype={"id": str})
    val_ids = set(split.loc[split["split"] == "validation", "id"])
    problems = []
    if p.ndim != 2 or p.shape[1] != 3:
        problems.append(f"probs shape {p.shape}, expected (n, 3)")
    if (p < 0).any() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-4):
        problems.append("probabilities are negative or rows do not sum to 1")
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    if set(ids) != val_ids:
        other = set(split.loc[split["split"] != "validation", "id"])
        problems.append(f"ids are not exactly the validation ids ({len(set(ids) & val_ids)}/{len(val_ids)} match; "
                        f"{len(set(ids) & other)} belong to train/test)")
    groups = None
    data = Path(args.data)
    if data.exists() and not problems:
        from src.baseline import load_data
        df, _ = load_data(data)
        lab = dict(zip(df.id.astype(str), df.label))
        if not np.array_equal(np.array([lab[i] for i in ids]), y):
            problems.append("labels y do not match train.csv for these ids")
        pg = dict(zip(df.id.astype(str), df.prompt_group))
        groups = np.array([pg[i] for i in ids])
    if problems:
        raise SystemExit("REJECTED:\n  - " + "\n  - ".join(problems))

    out = pred_path(Path(args.results), args.model, args.variant, args.seed)
    if Path(args.npz).resolve() != out.resolve():
        shutil.copy(args.npz, out)
    s = summarize(y, p)
    s["log_loss_ci95"] = bootstrap_log_loss_ci(y, p, groups)
    write_json(Path(args.results) / "metrics" / f"{args.model}_{args.variant}_validation.json", {
        "model": args.model, "variant": args.variant, "base_model": args.base_model,
        "train_fraction": args.train_fraction, "seed": args.seed, "partition": "validation",
        "n_rows": int(len(y)), "notes": args.notes, "ingested_from": Path(args.npz).name,
        "bootstrap_groups": "prompt" if groups is not None else "rows (train.csv not available)",
        "validation_metrics": s})
    print(f"OK {args.model}/{args.variant}: {len(y):,} rows, log loss {s['log_loss']:.5f}, "
          f"accuracy {s['accuracy']:.4f}, macro F1 {s['macro_f1']:.4f}")
    print("Next: run_calibration.py, run_risk_coverage.py, summarize_results.py")


if __name__ == "__main__":
    main()
