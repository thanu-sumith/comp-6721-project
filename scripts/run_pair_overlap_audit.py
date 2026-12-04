"""Reconcile the two duplicate audits: same-prompt pairs vs response-text-only pairs.

  strict : key = (prompt, unordered response pair)   -> can an identical example cross a split?
  loose  : key = unordered response pair only        -> does the same answer text recur?
           (this is the definition behind the reported "27 groups / 196 rows")

Labels are canonicalised for A/B order before comparing, so a swapped copy with the same
winner is not counted as a conflict.

Usage:  python scripts/run_pair_overlap_audit.py --check
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_split, write_json  # noqa: E402
from src.models import swap_labels  # noqa: E402

EXPECTED = {"repeated_groups": 39, "conflicting_groups": 6,
            "loose_crossing_groups": 27, "loose_crossing_rows": 196}

def canonical(df):
    out = df.copy()
    swapped = (out.response_a_text > out.response_b_text).to_numpy()
    out["lo"] = np.where(swapped, out.response_b_text, out.response_a_text)
    out["hi"] = np.where(swapped, out.response_a_text, out.response_b_text)
    lab = out.label.to_numpy()
    out["canon_label"] = np.where(swapped, swap_labels(lab), lab)
    return out

def audit(df, split):
    t = canonical(df)
    t["split"] = list(split)

    strict = t.groupby(["prompt_text", "lo", "hi"]).agg(
        n=("canon_label", "size"), labels=("canon_label", "nunique"),
        splits=("split", "nunique"))
    rep = strict[strict.n > 1]
    strict_cross = strict[strict.splits > 1]

    loose = t.groupby(["lo", "hi"]).agg(
        n=("canon_label", "size"), splits=("split", "nunique"))
    loose_cross = loose[loose.splits > 1]
    idx = t.set_index(["lo", "hi"]).index
    loose_rows = t[idx.isin(loose_cross.index)]

    return {
        "n_rows": int(len(t)),
        "strict": {
            "repeated_groups": int(len(rep)),
            "repeated_rows": int(rep.n.sum()),
            "conflicting_groups": int((rep.labels > 1).sum()),
            "conflict_rate": round(float((rep.labels > 1).mean()), 4) if len(rep) else None,
            "crossing_groups": int(len(strict_cross)),
            "crossing_rows": int(strict_cross.n.sum()),
        },
        "loose_response_text_only": {
            "crossing_groups": int(len(loose_cross)),
            "crossing_rows": int(len(loose_rows)),
            "crossing_rows_by_split": loose_rows.split.value_counts().to_dict(),
        },
        "split_sizes": t.split.value_counts().to_dict(),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    df, fingerprint, split = load_split()
    res = audit(df, split)
    res["dataset_sha256"] = fingerprint
    write_json(ROOT / "results/metrics/pair_overlap_audit.json", res)

    s, l = res["strict"], res["loose_response_text_only"]
    print(f"strict  (prompt + pair)  repeated {s['repeated_groups']} groups / {s['repeated_rows']} rows"
          f", {s['conflicting_groups']} conflicting ({s['conflict_rate']:.1%})")
    print(f"strict  (prompt + pair)  crossing {s['crossing_groups']} groups / {s['crossing_rows']} rows")
    print(f"loose   (pair text only) crossing {l['crossing_groups']} groups / {l['crossing_rows']} rows"
          f" {l['crossing_rows_by_split']}")

    if args.check:
        actual = {"repeated_groups": s["repeated_groups"],
                  "conflicting_groups": s["conflicting_groups"],
                  "loose_crossing_groups": l["crossing_groups"],
                  "loose_crossing_rows": l["crossing_rows"]}
        for k, want in EXPECTED.items():
            print(f"  {'OK  ' if actual[k] == want else 'DIFF'} {k}: reported {want}, computed {actual[k]}")

if __name__ == "__main__":
    main()