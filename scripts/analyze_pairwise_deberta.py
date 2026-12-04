"""Behaviour analysis of the pairwise DeBERTa on the validation partition.

Slices accuracy / log loss by what the data looks like (length gap, ties, code,
refusals, multi-turn, truncation, confidence) and compares against the stacked
feature ensemble on the same rows. Validation only; the local test is untouched.

    python scripts/analyze_pairwise_deberta.py [--extra name=path.npz ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_predictions, load_split, numeric_features, write_json
from src.features import RESPONSE_FEATURES
from src.metrics import summarize

R = ROOT / "results"
MAIN = R / "deberta_pairwise/predictions/deberta__siamese_len512__seed42__validation.npz"
STACKED = R / "pairwise_comparison/predictions/pairwise__stacked__seed42__validation.npz"
CLASSES = ["A wins", "B wins", "tie"]


def stats(y, p, mask):
    mask = np.asarray(mask, bool)
    if mask.sum() == 0:
        return None
    yy, pp = y[mask], p[mask]
    ll = -np.log(np.clip(pp[np.arange(len(yy)), yy], 1e-15, 1))
    return {"n": int(mask.sum()), "share": float(mask.mean()), "log_loss": float(ll.mean()),
            "accuracy": float((pp.argmax(1) == yy).mean()),
            "true_tie_rate": float((yy == 2).mean()), "pred_tie_rate": float((pp.argmax(1) == 2).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extra", nargs="*", default=[], help="name=path.npz of more validation predictions")
    ap.add_argument("--out", type=Path, default=R / "deberta_pairwise/metrics/behaviour_analysis.json")
    args = ap.parse_args()

    df, fp, split = load_split()
    feats = numeric_features(df, fp)
    rows = np.flatnonzero((split == "validation").to_numpy())
    val = df.iloc[rows].reset_index(drop=True)
    FA, FB = feats.FA[rows], feats.FB[rows]
    col = {n: i for i, n in enumerate(RESPONSE_FEATURES)}

    ids, p, y = load_predictions(MAIN)
    assert np.array_equal(ids.astype(str), val.id.astype(str).to_numpy()) and np.array_equal(y, val.label.to_numpy())
    models = {"deberta_pairwise": p, "stacked": load_predictions(STACKED)[1]}
    for item in args.extra:
        name, path = item.split("=", 1)
        i2, q, y2 = load_predictions(path)
        assert np.array_equal(i2, ids) and np.array_equal(y2, y)
        models[name] = q
    models["blend_0.5"] = (models["deberta_pairwise"] + models["stacked"]) / 2

    words_a, words_b = np.expm1(FA[:, col["log_words"]]), np.expm1(FB[:, col["log_words"]])
    gap = np.abs(np.log1p(words_a) - np.log1p(words_b))  # log length ratio
    longer_is_a = words_a > words_b
    code = (FA[:, col["log_code_blocks"]] > 0) | (FB[:, col["log_code_blocks"]] > 0)
    refusal_a, refusal_b = FA[:, col["refusal_hits"]] > 0, FB[:, col["refusal_hits"]] > 0
    turns = val.prompt.map(lambda s: len(json.loads(s)))
    sim = feats.shared[rows][:, 2]  # word Jaccard between the two answers
    prompt_words = np.expm1(feats.shared[rows][:, 1])

    slices = {
        "all": np.ones(len(y), bool),
        "length gap: similar (<20% longer)": gap < np.log(1.2),
        "length gap: moderate (1.2-2x)": (gap >= np.log(1.2)) & (gap < np.log(2)),
        "length gap: large (>2x)": gap >= np.log(2),
        "answers very similar (word Jaccard > 0.5)": sim > 0.5,
        "answers different (Jaccard < 0.2)": sim < 0.2,
        "contains code": code,
        "no code": ~code,
        "exactly one answer refuses": refusal_a ^ refusal_b,
        "both refuse": refusal_a & refusal_b,
        "multi-turn conversation": turns.to_numpy() > 1,
        "single turn": turns.to_numpy() == 1,
        "short prompt (<=15 words)": prompt_words <= 15,
        "long prompt (>100 words)": prompt_words > 100,
        "both answers short (<100 words)": (words_a < 100) & (words_b < 100),
        "an answer exceeds ~400 words (truncated)": (words_a > 400) | (words_b > 400),
    }
    report = {"validation_rows": len(y), "local_test_scored": False, "models": {}, "slices": {}}
    for name, q in models.items():
        m = summarize(y, q)
        report["models"][name] = {k: m[k] for k in ["log_loss", "accuracy", "macro_f1", "per_class_f1", "predicted_class_share", "ece_top_label"]}
        report["models"][name]["confusion"] = pd.crosstab(y, q.argmax(1)).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0).values.tolist()
    for sname, mask in slices.items():
        report["slices"][sname] = {name: stats(y, q, mask) for name, q in models.items()}

    # Does the model just pick the longer answer?
    decisive = y != 2
    true_longer = np.where(longer_is_a, 0, 1)
    pred = p.argmax(1)
    report["length_behaviour"] = {
        "humans_pick_longer_when_decisive": float((y[decisive] == true_longer[decisive]).mean()),
        "model_picks_longer_when_it_picks_a_winner": float((pred[pred != 2] == true_longer[pred != 2]).mean()),
        "model_accuracy_when_human_picked_shorter": float((pred == y)[decisive & (y != true_longer)].mean()),
        "model_accuracy_when_human_picked_longer": float((pred == y)[decisive & (y == true_longer)].mean()),
    }
    # Confidence buckets: is the model's confidence honest?
    conf = p.max(1)
    edges = [0, .4, .5, .6, .7, 1.01]
    report["confidence"] = [{"range": f"{lo:.1f}-{min(hi, 1):.1f}", "n": int(((conf >= lo) & (conf < hi)).sum()),
                             "mean_confidence": float(conf[(conf >= lo) & (conf < hi)].mean()),
                             "accuracy": float((pred == y)[(conf >= lo) & (conf < hi)].mean())}
                            for lo, hi in zip(edges, edges[1:]) if ((conf >= lo) & (conf < hi)).sum()]
    # Where DeBERTa and the feature ensemble disagree, who is right?
    s_pred = models["stacked"].argmax(1)
    dis = pred != s_pred
    report["disagreement_with_stacked"] = {
        "share": float(dis.mean()), "deberta_right": float((pred == y)[dis].mean()),
        "stacked_right": float((s_pred == y)[dis].mean()), "neither_right": float(((pred != y) & (s_pred != y))[dis].mean()),
        "deberta_right_by_gap": {name: float((pred == y)[dis & m].mean()) for name, m in
                                 [("similar length", gap < np.log(1.2)), ("large gap", gap >= np.log(2))]},
        "stacked_right_by_gap": {name: float((s_pred == y)[dis & m].mean()) for name, m in
                                 [("similar length", gap < np.log(1.2)), ("large gap", gap >= np.log(2))]},
    }
    # Ties: probability the model gives to tie, by true class
    report["tie_probability_by_true_class"] = {CLASSES[c]: float(p[y == c, 2].mean()) for c in range(3)}
    write_json(args.out, report)
    print(json.dumps({k: report[k] for k in ["length_behaviour", "confidence", "disagreement_with_stacked", "tie_probability_by_true_class"]}, indent=1))
    print(f"{'slice':45s} {'share':>6s} " + " ".join(f"{m[:14]:>15s}" for m in models) + "   (accuracy / log loss)")
    for sname, d in report["slices"].items():
        first = next(v for v in d.values() if v)
        print(f"{sname:45s} {first['share']:6.1%} " + " ".join(f"{v['accuracy']:6.1%}/{v['log_loss']:.3f}" if v else " " * 15 for v in d.values()))


if __name__ == "__main__":
    main()
