"""ONE-SHOT evaluation on the held-out local test partition.

Run this exactly once, after every model choice is final. It refuses to run a second time
(per model) unless --force is given, so the test partition cannot quietly become a tuning set.

Classical models: re-select C by train-only grouped CV, fit on TRAIN, score the local test.
Optional temperature: --temperature T applies a scalar fitted on VALIDATION (see
results/metrics/calibration_study.json, key `temperature_full_validation`). Never fit it on test.
External predictions (e.g. DeBERTa): --npz path/to/test_probs.npz (keys ids, probs, y).

Usage
  python scripts/run_local_test.py --model numeric_hgb --variant swapaug --temperature 0.915
  python scripts/run_local_test.py --npz results/predictions/deberta__swapaug__seed42__test.npz --name deberta
Output: results/metrics/local_test_<name>.json
"""
import argparse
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
    ap.add_argument("--npz", default=None, help="Pre-computed test probabilities (keys ids, probs, y).")
    ap.add_argument("--name", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if bool(args.model) == bool(args.npz):
        raise SystemExit("Give exactly one of --model or --npz.")
    name = args.name or (f"{args.model}__{args.variant}" if args.model else Path(args.npz).stem)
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
        ids, p, y_ext = load_predictions(args.npz)
        order = {i: k for k, i in enumerate(df.id.astype(str).to_numpy()[te])}
        if set(ids) != set(order):
            raise SystemExit("Test ids in the npz do not match the saved local test partition.")
        p = p[np.argsort([order[i] for i in ids])]
        selection = {"protocol": "external predictions"}
    else:
        kind, swap = args.model, args.variant == "swapaug"
        feats = numeric_features(df, fingerprint, args.cache) if kind.startswith("numeric") else build_tfidf(df, tr)
        f_tr, f_te = feats.take(np.where(tr)[0]), feats.take(np.where(te)[0])
        C, selection = select_C(kind, f_tr, y[tr], df.prompt_group.to_numpy()[tr],
                                DEFAULT_GRIDS[kind], seed=42, swap_aug=swap, tag=name)
        p = PreferenceModel(kind, args.seed, C, swap).fit(f_tr, y[tr]).predict_proba(f_te)

    prior = class_prior_probs(y[tr], int(te.sum()))
    res = {"name": name, "partition": "local_test", "dataset_sha256": fingerprint,
           "n_rows": int(te.sum()), "selection": selection,
           "raw": {**summarize(y_te, p), "log_loss_ci95": bootstrap_log_loss_ci(y_te, p, groups_te)},
           "class_prior_reference": summarize(y_te, prior)}
    if args.temperature:
        pc = apply_temperature(p, args.temperature)
        res["temperature_from_validation"] = args.temperature
        res["calibrated"] = {**summarize(y_te, pc), "log_loss_ci95": bootstrap_log_loss_ci(y_te, pc, groups_te)}
    write_json(out_path, res)
    print(f"{name}: local-test log loss {res['raw']['log_loss']:.5f} "
          f"(prior {res['class_prior_reference']['log_loss']:.5f}), accuracy {res['raw']['accuracy']:.4f}")
    print(f"Saved {out_path.name}. Do not re-run to tune.")


if __name__ == "__main__":
    main()
