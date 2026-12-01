"""Write the Kaggle submission.csv from saved test probabilities (any model).

Input: a *__kaggle_test.npz produced by finetune_lora.py / finetune_deberta.py (--kaggle-test).
Checks row count and id order against data/raw/test.csv, that each row sums to 1, no NaN, and that
the predicted class mix is not degenerate. Column order: id, winner_model_a, winner_model_b, winner_tie.

Usage:  python scripts/submission_from_probs.py results/predictions/lora__qlora__kaggle_test.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kaggle_test import CLASS_COLS  # noqa: E402
from src.metrics import normalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--test", default=str(ROOT / "data/raw/test.csv"))
    ap.add_argument("--out", default=str(ROOT / "submission.csv"))
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=False)
    ids, p = z["ids"].astype(str), normalize(z["probs"])
    test_ids = pd.read_csv(args.test, usecols=["id"])["id"].astype(str).to_numpy()
    if len(ids) != len(test_ids) or not np.array_equal(ids, test_ids):
        raise SystemExit("ids do not match test.csv (count or order).")
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
        raise SystemExit("NaN or non-normalised probabilities.")
    share = np.bincount(p.argmax(1), minlength=3) / len(p)
    if share.max() > 0.9:
        raise SystemExit(f"Degenerate predicted class mix {share.round(3)}; do not submit.")
    out = pd.DataFrame(p, columns=CLASS_COLS); out.insert(0, "id", test_ids)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(out):,} rows); predicted class shares {share.round(3)}")


if __name__ == "__main__":
    main()
