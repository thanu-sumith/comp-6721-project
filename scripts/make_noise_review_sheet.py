"""Build a BLIND manual-review sheet for the label-noise audit.

  python scripts/make_noise_review_sheet.py            # default: 50 flagged + 50 matched control rows
Outputs (results/metrics/):
  noise_review_sheet.csv  -> give to the two reviewers (no hint which rows were flagged)
  noise_review_key.csv    -> keep private: row_id -> real id + group_type (flagged / control)
Reviewers fill columns reviewer_1 / reviewer_2 with: yes | no | unclear
  (question: "Given the prompt and both responses, is the given label plausible?")
Then run scripts/fill_avani_report.py. Only TRAIN rows are shown (validation/test are never read)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LAB = {0: "A wins", 1: "B wins", 2: "tie"}


def join(s):
    try:
        return "\n".join("" if x is None else str(x) for x in json.loads(s))
    except Exception:
        return str(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", default=str(ROOT / "data/raw/train.csv"))
    ap.add_argument("--flagged", default=str(ROOT / "results/metrics/noise_audit_flagged_ids.csv"))
    ap.add_argument("--splits", default=str(ROOT / "data/splits/split_ids.csv"))
    a = ap.parse_args()
    df = pd.read_csv(a.train)
    fl = pd.read_csv(a.flagged)
    idcol = "id" if "id" in fl.columns else fl.columns[0]
    flagged_ids = set(fl[idcol].astype(df["id"].dtype))
    df["y"] = np.select([df.winner_model_a == 1, df.winner_model_b == 1], [0, 1], default=2)

    pool = df
    try:                                   # restrict the control pool to the TRAIN split
        sp = pd.read_csv(a.splits)
        sid = "id" if "id" in sp.columns else sp.columns[0]
        scol = "split" if "split" in sp.columns else sp.columns[1]
        train_ids = set(sp.loc[sp[scol].astype(str).str.lower() == "train", sid].astype(df["id"].dtype))
        pool = df[df["id"].isin(train_ids)]
    except Exception as e:
        print("WARNING: could not read split file (", e, ") -> control rows drawn from the whole file.")

    rng = np.random.RandomState(a.seed)
    fpool = pool[pool["id"].isin(flagged_ids)]
    f = fpool.iloc[rng.permutation(len(fpool))[: a.n]]
    cpool = pool[~pool["id"].isin(flagged_ids)]
    ctrl = []
    for lab, k in f["y"].value_counts().items():        # control matched on label mix
        c = cpool[cpool["y"] == lab]
        ctrl.append(c.iloc[rng.permutation(len(c))[:k]])
    c = pd.concat(ctrl)
    both = pd.concat([f.assign(group_type="flagged"), c.assign(group_type="control")])
    both = both.iloc[rng.permutation(len(both))].reset_index(drop=True)
    both["row_id"] = np.arange(1, len(both) + 1)
    sheet = pd.DataFrame({
        "row_id": both.row_id,
        "prompt": both.prompt.map(join).str.slice(0, 600),
        "response_a": both.response_a.map(join).str.slice(0, 900),
        "response_b": both.response_b.map(join).str.slice(0, 900),
        "given_label": both.y.map(LAB),
        "reviewer_1": "", "reviewer_2": ""})
    out = ROOT / "results/metrics"
    sheet.to_csv(out / "noise_review_sheet.csv", index=False, encoding="utf-8-sig")
    both[["row_id", "id", "group_type"]].to_csv(out / "noise_review_key.csv", index=False)
    print(f"flagged available in train: {len(fpool)}; sheet rows: {len(sheet)} "
          f"({(both.group_type == 'flagged').sum()} flagged, {(both.group_type == 'control').sum()} control)")
    print("Open results/metrics/noise_review_sheet.csv in Excel, fill reviewer_1 / reviewer_2 (yes/no/unclear).")


if __name__ == "__main__":
    main()