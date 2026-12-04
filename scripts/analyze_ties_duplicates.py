"""Why are ties hard, and do cross-partition duplicate response pairs change the LoRA results?

Validation only; the local test partition is never touched. Writes
  results/metrics/ties_and_duplicates.json

1. Tie structure in the labels: how the tie rate depends on the length gap between the two responses.
2. Tie behaviour of the LoRA models (seed-averaged probabilities per configuration): share predicted,
   recall, precision, F1 and a one-vs-rest AUC for the tie probability, next to the AUC of the
   absolute log length ratio.
3. Sensitivity to duplicates: validation log loss with and without the rows whose (unordered)
   response pair also appears in another partition (the 27 cross-partition groups from the audit).

Run from the repo root (needs data/raw/train.csv and the saved split).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_predictions, load_split, write_json  # noqa: E402
from src.metrics import normalize  # noqa: E402

MODEL = "lora-qwen2.5-0.5b"
CONFIGS = ["plain-len512", "swapaug-len256", "swapaug-len512", "swapaug-len1024"]
SEEDS = (42, 43, 44)


def nll(y, p):
    return -np.log(normalize(p)[np.arange(len(y)), y])


def main():
    df, _, split = load_split()
    split = split.to_numpy()
    la = df.response_a_text.str.len().to_numpy()
    lb = df.response_b_text.str.len().to_numpy()
    gap = np.abs(np.log1p(la) - np.log1p(lb))
    y_all = df.label.to_numpy()
    out = {}

    # 1. tie rate by length gap (train + validation labels; the local test partition is excluded)
    use = split != "test"
    q = pd.qcut(gap[use], 4, labels=False, duplicates="drop")
    rows = []
    for k in range(4):
        m = q == k
        rows.append({"quartile": k + 1, "tie_rate": float((y_all[use][m] == 2).mean()),
                     "gap_min": float(gap[use][m].min()), "gap_max": float(gap[use][m].max()),
                     "n": int(m.sum())})
    out["tie_rate_by_length_gap_quartile"] = rows
    out["tie_rate_overall_train_val"] = float((y_all[use] == 2).mean())
    emp = (la == 0) | (lb == 0)
    out["tie_rate_when_a_response_is_empty"] = {
        "n": int((emp & use).sum()), "tie_rate": float((y_all[use & emp] == 2).mean())}

    # 2/3. LoRA predictions on validation
    val_ids = None
    preds = {}
    for c in CONFIGS:
        ps = []
        for s in SEEDS:
            ids, p, y = load_predictions(ROOT / "results" / "predictions" / f"{MODEL}__{c}__seed{s}__validation.npz")
            ps.append(p)
            val_ids = ids
        preds[c] = (np.mean(ps, axis=0), ps, y)
    id_to_row = {str(i): k for k, i in enumerate(df.id.astype(str))}
    rows_idx = np.array([id_to_row[str(i)] for i in val_ids])
    y = preds[CONFIGS[0]][2]
    tie = y == 2
    gap_v = gap[rows_idx]
    out["length_gap_auc_for_tie"] = float(roc_auc_score(tie, -gap_v))  # small gap -> tie
    out["tie_share_validation"] = float(tie.mean())

    # duplicates: validation rows whose unordered response pair occurs in another partition
    pair = pd.Series([json.dumps(sorted(p), ensure_ascii=False)
                      for p in zip(df.response_a_text, df.response_b_text)], dtype=object).to_numpy(dtype=object)
    tab = pd.DataFrame({"pair": pair, "split": split})
    nsplit = tab.groupby("pair")["split"].nunique()
    crossing = set(nsplit[nsplit > 1].index)
    in_cross = np.array([pair[r] in crossing for r in rows_idx])
    train_pairs = set(tab.pair[tab.split == "train"])
    in_train = np.array([pair[r] in train_pairs for r in rows_idx])
    out["validation_rows_in_cross_partition_pair_groups"] = int(in_cross.sum())
    out["validation_rows_whose_pair_is_also_in_train"] = int(in_train.sum())

    cfg = {}
    for c, (pm, ps, _) in preds.items():
        pred = pm.argmax(1)
        tp = int(((pred == 2) & tie).sum())
        rec, prec = tp / max(tie.sum(), 1), tp / max((pred == 2).sum(), 1)
        ll_all = float(np.mean([nll(y, p).mean() for p in ps]))
        ll_clean = float(np.mean([nll(y[~in_cross], p[~in_cross]).mean() for p in ps]))
        cfg[c] = {
            "predicted_tie_share": float((pred == 2).mean()),
            "tie_recall": rec, "tie_precision": prec,
            "tie_f1": float(2 * rec * prec / (rec + prec)) if rec + prec else 0.0,
            "tie_auc": float(roc_auc_score(tie, pm[:, 2])),
            "mean_p_tie_true_ties": float(pm[tie, 2].mean()),
            "mean_p_tie_other": float(pm[~tie, 2].mean()),
            "log_loss_all": ll_all, "log_loss_without_duplicate_rows": ll_clean,
            "change_when_dropping_duplicates": ll_clean - ll_all,
        }
    out["lora_configs"] = cfg
    write_json(ROOT / "results" / "metrics" / "ties_and_duplicates.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
