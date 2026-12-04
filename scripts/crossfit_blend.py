"""Cross-fitted blend weights for saved validation predictions.

Validation rows are split into prompt-grouped folds. For each fold, blend
weights (grid over the simplex) and a temperature are fitted on the OTHER folds
and applied to the held-out fold, so every reported number is scored on rows
its weights never saw. Weights refitted on all validation rows are also saved.

The final model uses FIXED weights chosen as a prior before scoring (equal weights for
DeBERTa and the stacked ensemble); only its temperature is fitted, and it is cross-fitted
too. The tuned-weight candidates are reported for comparison only.

    python scripts/crossfit_blend.py
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baseline import load_data
from src.calibration import apply_temperature, fit_temperature
from src.experiment import load_predictions, write_json
from src.metrics import normalize, summarize

P = ROOT / "results"
SOURCES = {
    "deberta_pairwise": [P / "deberta_pairwise/predictions/deberta__siamese_len512__seed43__validation.npz"],
    "stacked": [P / "pairwise_comparison/predictions/pairwise__stacked__seed42__validation.npz"],
    "lora_swapaug512": [P / f"predictions/lora-qwen2.5-0.5b__swapaug-len512__seed{s}__validation.npz" for s in (42, 43, 44)],
    "deberta_first_run": [P / "deberta_v3_xsmall/predictions/deberta__v3xsmall_len256__seed42__validation.npz"],
}
CANDIDATES = {
    "deberta_pairwise": ["deberta_pairwise"],
    "stacked": ["stacked"],
    "deberta_pairwise+stacked": ["deberta_pairwise", "stacked"],
    "deberta_pairwise+stacked+lora": ["deberta_pairwise", "stacked", "lora_swapaug512"],
    "final_blend_fixed_0.5": ["deberta_pairwise", "stacked"],
}
FIXED_WEIGHTS = {"final_blend_fixed_0.5": [0.5, 0.5]}  # a prior, never tuned on validation


def nll(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())


def simplex(k, step):
    n = round(1 / step)
    return [np.array(c) / n for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]


def fit(y, probs, step, fixed=None):
    """Best simplex weights (or the fixed ones), then a temperature, on the rows given."""
    if fixed is not None:
        w = np.asarray(fixed, dtype=float)
    else:
        grid = simplex(len(probs), step)
        w = min(grid, key=lambda w: nll(y, normalize(sum(wi * p for wi, p in zip(w, probs)))))
    T = fit_temperature(y, normalize(sum(wi * p for wi, p in zip(w, probs))))
    return w, T


def apply(w, T, probs):
    return apply_temperature(normalize(sum(wi * p for wi, p in zip(w, probs))), T)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=P / "deberta_pairwise/metrics/crossfit_blend.json")
    args = ap.parse_args()

    loaded, ids, y = {}, None, None
    for name, paths in SOURCES.items():
        parts = [load_predictions(p) for p in paths]
        for i, _, yy in parts:
            if ids is None:
                ids, y = i, yy
            if not (np.array_equal(i, ids) and np.array_equal(yy, y)):
                raise ValueError(f"{name}: ids/labels not aligned with the validation partition")
        loaded[name] = normalize(np.mean([p for _, p, _ in parts], axis=0))
    df, _ = load_data()
    groups = df.set_index(df.id.astype(str)).loc[ids.astype(str), "prompt_group"].to_numpy()
    folds = list(StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed).split(ids, y, groups))

    report = {"validation_rows": len(y), "folds": args.folds, "grouping": "prompt_group",
              "weight_grid_step": args.step, "local_test_scored": False, "candidates": {}}
    crossfit_probs = {}
    for cand, members in CANDIDATES.items():
        probs = [loaded[m] for m in members]
        out, fold_fits = np.zeros((len(y), 3)), []
        for fit_idx, held in folds:
            w, T = fit(y[fit_idx], [p[fit_idx] for p in probs], args.step, FIXED_WEIGHTS.get(cand))
            out[held] = apply(w, T, [p[held] for p in probs])
            fold_fits.append({"weights": dict(zip(members, w.round(3).tolist())), "temperature": round(T, 4)})
        w_all, T_all = fit(y, probs, args.step, FIXED_WEIGHTS.get(cand))
        crossfit_probs[cand] = out
        m = summarize(y, out)
        report["candidates"][cand] = {
            "members": members, "crossfit": {k: m[k] for k in ["log_loss", "accuracy", "macro_f1", "per_class_f1", "ece_top_label"]},
            "per_fold": fold_fits,
            "final_weights_all_validation": {"weights": dict(zip(members, w_all.round(3).tolist())), "temperature": round(T_all, 4)}}

    # Paired, prompt-grouped bootstrap of per-row log-loss differences vs the best single model.
    ug, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(args.seed)
    draws = [np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(2000)]
    row = lambda p: -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    ref = row(crossfit_probs["deberta_pairwise"])
    for cand, p in crossfit_probs.items():
        d = row(p) - ref
        s, n = np.bincount(inv, d), np.bincount(inv)
        boot = [(w * s).sum() / (w * n).sum() for w in draws]
        report["candidates"][cand]["vs_deberta_pairwise"] = {
            "mean_log_loss_difference": float(d.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    best = min(report["candidates"], key=lambda c: report["candidates"][c]["crossfit"]["log_loss"])
    report["lowest_crossfit_log_loss"] = best
    report["final_model"] = {"candidate": "final_blend_fixed_0.5", "weights_fixed_a_priori": FIXED_WEIGHTS["final_blend_fixed_0.5"],
                             "temperature_for_test": report["candidates"]["final_blend_fixed_0.5"]["final_weights_all_validation"]["temperature"]}
    report["first_deberta_run_raw"] = {k: summarize(y, loaded["deberta_first_run"])[k] for k in ["log_loss", "accuracy", "macro_f1"]}
    write_json(args.out, report)
    for cand, r in report["candidates"].items():
        c, v = r["crossfit"], r["vs_deberta_pairwise"]
        print(f"{cand:32s} log loss {c['log_loss']:.4f}  acc {c['accuracy']:.4f}  F1 {c['macro_f1']:.4f}  "
              f"vs DeBERTa {v['mean_log_loss_difference']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]  "
              f"final w {r['final_weights_all_validation']}")
    print("final model:", report["final_model"], "->", args.out)


if __name__ == "__main__":
    main()
