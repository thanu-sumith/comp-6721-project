"""ONE-SHOT evaluation on the held-out local test partition.

Run this exactly once, after every model choice is final. It refuses to run a second time
(per model) unless --force is given, so the test partition cannot quietly become a tuning set.

Classical models: re-select C by train-only grouped CV, fit on TRAIN, score the local test.
Optional temperature: --temperature T applies a scalar fitted on VALIDATION (see
results/metrics/calibration_study.json, key `temperature_full_validation`). Never fit it on test.
External predictions (e.g. DeBERTa): --npz path/to/test_probs.npz (keys ids, probs, y).
Blend of external predictions: give several --npz files and --weights fixed in advance
(a prior, not tuned on validation); the weighted average is scored once, as one model.

Usage
  python scripts/run_local_test.py --model numeric_hgb --variant swapaug --temperature 0.915
  python scripts/run_local_test.py --npz results/predictions/deberta__swapaug__seed42__test.npz --name deberta
  python scripts/run_local_test.py --npz deberta_test.npz stacked_test.npz --weights 0.5 0.5 \
      --temperature 0.9452 --name final_blend
Every run also reports the same metrics with the test rows removed whose unordered response
pair (A, B) also occurs in the training or validation partition (the cross-split duplicates
found by scripts/lab04_report_evidence.py), so their effect is visible in the same one shot.
Output: results/metrics/local_test_<name>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.calibration import apply_temperature  # noqa: E402
from src.experiment import (load_predictions, load_split, numeric_features, write_json)  # noqa: E402
from src.features import build_tfidf  # noqa: E402
from src.metrics import bootstrap_log_loss_ci, summarize  # noqa: E402
from src.models import KINDS, PreferenceModel, class_prior_probs  # noqa: E402
from src.selection import DEFAULT_GRIDS, select_C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--model", choices=KINDS, default=None)
    ap.add_argument("--variant", choices=["plain", "swapaug"], default="swapaug")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--npz", nargs="+", default=None,
                    help="Pre-computed test probabilities (keys ids, probs, y). Several files = a blend.")
    ap.add_argument("--weights", nargs="+", type=float, default=None,
                    help="Fixed blend weights, one per --npz file (required for a blend; must sum to 1).")
    ap.add_argument("--name", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if bool(args.model) == bool(args.npz):
        raise SystemExit("Give exactly one of --model or --npz.")
    if args.npz and len(args.npz) > 1:
        if not args.weights or len(args.weights) != len(args.npz) or abs(sum(args.weights) - 1) > 1e-9 \
                or min(args.weights) < 0:
            raise SystemExit("A blend needs one non-negative --weights value per --npz file, summing to 1.")
        if not args.name:
            raise SystemExit("Give --name for a blend.")
    elif args.weights:
        raise SystemExit("--weights is only for a blend of several --npz files.")
    name = args.name or (f"{args.model}__{args.variant}" if args.model else Path(args.npz[0]).stem)
    results = Path(args.results)
    out_path = results / "metrics" / f"local_test_{name}.json"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path.name} already exists: the local test was already scored for "
                         f"'{name}'. Re-scoring would turn it into a tuning set. Use --force only "
                         "to reproduce, and report the first run.")

    df, fingerprint, split = load_split(args.data, args.splits)
    y = df.label.to_numpy()
    tr, te = (split == "train").to_numpy(), (split == "test").to_numpy()
    groups_te = df.prompt_group.to_numpy()[te]
    y_te = y[te]

    if args.npz:
        order = {i: k for k, i in enumerate(df.id.astype(str).to_numpy()[te])}
        parts = []
        for path in args.npz:
            ids, q, y_ext = load_predictions(path)
            ids = np.asarray(ids).astype(str)
            if len(ids) != len(order) or set(ids) != set(order):
                raise SystemExit(f"{path}: test ids do not match the saved local test partition.")
            idx = np.argsort([order[i] for i in ids])
            if not np.array_equal(np.asarray(y_ext)[idx], y_te):
                raise SystemExit(f"{path}: labels do not match the saved local test partition.")
            parts.append(q[idx])
        weights = args.weights or [1.0]
        p = sum(w * q for w, q in zip(weights, parts))
        p = p / p.sum(1, keepdims=True)
        selection = {"protocol": "external predictions" if len(parts) == 1 else "fixed-weight blend of external predictions",
                     "files": [str(x) for x in args.npz], "weights": weights}
    else:
        kind, swap = args.model, args.variant == "swapaug"
        feats = numeric_features(df, fingerprint, args.cache) if kind.startswith("numeric") else build_tfidf(df, tr)
        f_tr, f_te = feats.take(np.where(tr)[0]), feats.take(np.where(te)[0])
        C, selection = select_C(kind, f_tr, y[tr], df.prompt_group.to_numpy()[tr],
                                DEFAULT_GRIDS[kind], seed=42, swap_aug=swap, tag=name)
        p = PreferenceModel(kind, args.seed, C, swap).fit(f_tr, y[tr]).predict_proba(f_te)

    pairs = np.array([json.dumps(sorted(pair), ensure_ascii=False)
                      for pair in zip(df.response_a_text, df.response_b_text)])
    seen = set(pairs[~te])  # pairs present in training or validation
    dup = np.array([pair in seen for pair in pairs[te]])

    prior = class_prior_probs(y[tr], int(te.sum()))
    res = {"name": name, "partition": "local_test", "dataset_sha256": fingerprint,
           "n_rows": int(te.sum()), "selection": selection,
           "raw": {**summarize(y_te, p), "log_loss_ci95": bootstrap_log_loss_ci(y_te, p, groups_te)},
           "class_prior_reference": summarize(y_te, prior)}
    if args.temperature:
        pc = apply_temperature(p, args.temperature)
        res["temperature_from_validation"] = args.temperature
        res["calibrated"] = {**summarize(y_te, pc), "log_loss_ci95": bootstrap_log_loss_ci(y_te, pc, groups_te)}
    keep = ~dup
    res["excluding_cross_split_duplicates"] = {
        "rows_removed": int(dup.sum()), "n_rows": int(keep.sum()),
        "raw": summarize(y_te[keep], p[keep]),
        **({"calibrated": summarize(y_te[keep], apply_temperature(p[keep], args.temperature))} if args.temperature else {})}
    write_json(out_path, res)
    print(f"{name}: local-test log loss {res['raw']['log_loss']:.5f} "
          f"(prior {res['class_prior_reference']['log_loss']:.5f}), accuracy {res['raw']['accuracy']:.4f}")
    print(f"Saved {out_path.name}. Do not re-run to tune.")


if __name__ == "__main__":
    main()
