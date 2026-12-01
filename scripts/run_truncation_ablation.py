"""Truncation-length ablation (proposal section 4): how many characters of each response
does the TF-IDF model need?

Trains the TF-IDF + logistic-regression model on TRAIN only, at several response truncation
lengths, and scores VALIDATION. C is fixed to the value already selected by train-only CV in
results/metrics/baselines__tfidf_lr__<variant>.json (falls back to 0.3), so the only thing that
changes between rows is the truncation length. The local test partition is never scored.

Usage:  python scripts/run_truncation_ablation.py [--lengths 500 1000 2500 5000 10000]
Output: results/metrics/truncation_ablation.json, results/figures/truncation_ablation.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_split, write_json  # noqa: E402
from src.features import build_tfidf  # noqa: E402
from src.metrics import bootstrap_log_loss_ci, summarize  # noqa: E402
from src.models import PreferenceModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--cache", default=None)  # accepted for interface parity
    ap.add_argument("--lengths", nargs="+", type=int, default=[500, 1000, 2500, 5000, 10000])
    ap.add_argument("--variant", default="swapaug", choices=["plain", "swapaug"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = ap.parse_args()
    results = Path(args.results)

    shard = results / "metrics" / f"baselines__tfidf_lr__{args.variant}.json"
    C = json.loads(shard.read_text())["chosen_C"] if shard.exists() else 0.3
    print(f"Using C = {C} (train-CV selected) for every truncation length")

    df, fingerprint, split = load_split(args.data, args.splits)
    y = df.label.to_numpy()
    tr, va = (split == "train").to_numpy(), (split == "validation").to_numpy()
    groups_va = df.prompt_group.to_numpy()[va]
    rows = []
    for L in args.lengths:
        feats = build_tfidf(df, tr, max_chars=L)
        f_tr, f_va = feats.take(np.where(tr)[0]), feats.take(np.where(va)[0])
        lls, accs = [], []
        for seed in args.seeds:
            m = PreferenceModel("tfidf_lr", seed, C, args.variant == "swapaug").fit(f_tr, y[tr])
            p = m.predict_proba(f_va)
            s = summarize(y[va], p)
            lls.append(s["log_loss"]); accs.append(s["accuracy"])
        lo, hi = bootstrap_log_loss_ci(y[va], p, groups_va)
        rows.append({"max_chars": L, "log_loss": float(np.mean(lls)), "accuracy": float(np.mean(accs)),
                     "macro_f1": s["macro_f1"], "log_loss_ci95": [lo, hi], "seeds": args.seeds})
        print(f"max_chars {L:>6}  log loss {rows[-1]['log_loss']:.5f}  acc {rows[-1]['accuracy']:.4f}")

    write_json(results / "metrics" / "truncation_ablation.json",
               {"model": "tfidf_lr", "variant": args.variant, "C": C, "partition": "validation",
                "dataset_sha256": fingerprint, "rows": rows})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.errorbar([r["max_chars"] for r in rows], [r["log_loss"] for r in rows],
                yerr=[[r["log_loss"] - r["log_loss_ci95"][0] for r in rows],
                      [r["log_loss_ci95"][1] - r["log_loss"] for r in rows]], marker="o", capsize=3)
    ax.set_xscale("log"); ax.set_xlabel("Characters kept per response"); ax.set_ylabel("Validation log loss")
    ax.set_title("TF-IDF truncation ablation (95% prompt-group bootstrap)")
    (results / "figures").mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(results / "figures" / "truncation_ablation.png", dpi=200)
    print("Saved truncation_ablation.json/.png. Local test NOT scored.")


if __name__ == "__main__":
    main()
