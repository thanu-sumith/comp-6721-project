"""Summarise the LoRA runs: seed means, paired ablation tests, calibration. Validation only.

Reads results/metrics/lora-*__seed*.json and results/predictions/lora-*__validation.npz
(written by scripts/run_lora.py) and writes
  results/metrics/lora_summary.json
  reports/lora_results.md

Comparisons are PAIRED on the same validation rows: the per-row negative log-likelihood of one
configuration minus another's, with a 95% bootstrap interval that resamples whole prompt groups
(rows sharing a prompt are not independent). An interval that contains 0 means the difference
is not distinguishable from noise on this validation set. Temperature is cross-fitted by
prompt group inside validation (src.calibration), so no row is scored by a calibrator that
saw it. The local test partition is never touched.

Run from the repo root, with the GPU idle (it loads train.csv to recover prompt groups).
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.calibration import crossfit_temperature  # noqa: E402
from src.experiment import load_predictions, load_split, write_json  # noqa: E402
from src.metrics import normalize, summarize  # noqa: E402

PAT = re.compile(r"^(?P<model>.+?)__(?P<variant>.+?)__seed(?P<seed>\d+)\.json$")
BOOT = 2000


def nll_rows(y, p):
    return -np.log(normalize(p)[np.arange(len(y)), y])


def group_bootstrap(diff, groups, n_boot=BOOT, seed=0):
    """Mean of per-row `diff` with a 95% interval resampling whole prompt groups."""
    codes = np.unique(groups, return_inverse=True)[1]
    k = codes.max() + 1
    sums, cnts = np.bincount(codes, weights=diff, minlength=k), np.bincount(codes, minlength=k)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, k)
        draws[b] = sums[pick].sum() / cnts[pick].sum()
    return float(diff.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def ms(vals, nd=4):
    v = np.asarray(vals, float)
    return f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--report", default=str(ROOT / "reports" / "lora_results.md"))
    args = ap.parse_args()
    R = Path(args.results)

    runs = defaultdict(list)  # (model, variant) -> [(seed, metrics json)]
    for f in sorted((R / "metrics").glob("lora-*__seed*.json")):
        m = PAT.match(f.name)
        if m:
            runs[(m["model"], m["variant"])].append((int(m["seed"]), json.loads(f.read_text())))
    if not runs:
        sys.exit("No lora-*__seed*.json files found. Run scripts/run_lora_experiments.sh first.")

    df, fingerprint, split = load_split(args.data, args.splits)
    group_of = dict(zip(df.id.astype(str), df.prompt_group))

    preds = {}  # (model, variant, seed) -> (ids, probs, y)
    for (model, variant), lst in runs.items():
        for seed, _ in lst:
            preds[(model, variant, seed)] = load_predictions(
                R / "predictions" / f"{model}__{variant}__seed{seed}__validation.npz")
    first = next(iter(preds.values()))
    ids, y = first[0], first[2]
    for k, (i, _, yy) in preds.items():  # every run must be scored on the identical rows
        assert np.array_equal(i, ids) and np.array_equal(yy, y), f"row mismatch in {k}"
    groups = np.array([group_of[i] for i in ids])
    prior = np.bincount(df.label.to_numpy()[(split == "train").to_numpy()], minlength=3)
    prior = prior / prior.sum()
    prior_ll = float(-np.mean(np.log(prior[y])))

    out = {"dataset_sha256": fingerprint, "n_validation": int(len(y)), "prior_log_loss": prior_ll,
           "configs": {}, "paired": {}}
    avg_nll = {}  # (model, variant) -> per-row NLL averaged over seeds
    for key, lst in sorted(runs.items()):
        model, variant = key
        seeds = [s for s, _ in lst]
        sm = [summarize(y, preds[(model, variant, s)][1]) for s in seeds]
        cal = [summarize(y, crossfit_temperature(y, preds[(model, variant, s)][1], groups)[0])
               for s in seeds]
        avg_nll[key] = np.mean([nll_rows(y, preds[(model, variant, s)][1]) for s in seeds], axis=0)
        out["configs"][f"{model}/{variant}"] = {
            "seeds": seeds, "n_train": lst[0][1]["n_train"],
            "log_loss": [r["log_loss"] for r in sm], "accuracy": [r["accuracy"] for r in sm],
            "macro_f1": [r["macro_f1"] for r in sm], "ece": [r["ece_top_label"] for r in sm],
            "log_loss_temp_scaled": [r["log_loss"] for r in cal],
            "ece_temp_scaled": [r["ece_top_label"] for r in cal],
            "ab_flip_rate": [j["ab_flip_rate"] for _, j in lst],
            "log_loss_order_AB": [j["order_AB"]["log_loss"] for _, j in lst],
            "log_loss_order_BA": [j["order_BA"]["log_loss"] for _, j in lst],
            "predicted_share_A_B_tie": np.mean([r["predicted_class_share"] for r in sm], axis=0).tolist(),
            "per_class_f1": np.mean([r["per_class_f1"] for r in sm], axis=0).tolist(),
            "train_minutes": [j["train_seconds"] / 60 for _, j in lst],
        }

    def paired(a, b, label):  # positive gain = `a` has LOWER log loss (better) than `b`
        """Compare two configurations on the seeds they BOTH have (seed-averaged per-row NLL)."""
        if a not in runs or b not in runs:
            return
        common = sorted({s for s, _ in runs[a]} & {s for s, _ in runs[b]})
        if not common:
            return
        nll = lambda k: np.mean([nll_rows(y, preds[(k[0], k[1], s)][1]) for s in common], axis=0)  # noqa: E731
        mean, lo, hi = group_bootstrap(nll(b) - nll(a), groups)
        out["paired"][label] = {"better": a[1], "than": b[1], "log_loss_gain": mean,
                                "ci95": [lo, hi], "note": f"seeds {common}"}

    model = next(iter(runs))[0]
    base = (model, "swapaug-len512")
    paired(base, (model, "plain-len512"), "swap augmentation (swapaug-len512 vs plain-len512)")
    paired(base, (model, "swapaug-len256"), "length 512 vs 256")
    paired((model, "swapaug-len1024"), base, "length 1024 vs 512")

    baselines = None
    bt = R / "metrics" / "experiment_table.json"
    if bt.exists():
        baselines = json.loads(bt.read_text())
        out["team_baselines_for_context"] = [
            {k: r.get(k) for k in ("model", "variant", "log_loss", "accuracy", "macro_f1", "ece")}
            for r in baselines["rows"]]
    write_json(R / "metrics" / "lora_summary.json", out)

    L = ["# LoRA fine-tuning results (validation)", "",
         f"Generated by `scripts/summarize_lora.py`. {out['n_validation']:,} validation rows, "
         f"class-prior log loss {prior_ll:.4f}. Mean ± standard deviation over seeds "
         "(one number when only one seed was run). Local test partition not scored.", "",
         "| Configuration | Train rows | Seeds | Log loss | Gain over prior | Accuracy | Macro F1 | ECE | "
         "Log loss, temp.-scaled | A/B flip rate |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, c in out["configs"].items():
        gain = [prior_ll - v for v in c["log_loss"]]
        L.append(f"| {name} | {c['n_train']:,} | {len(c['seeds'])} | {ms(c['log_loss'])} | {ms(gain)} | "
                 f"{ms(c['accuracy'])} | {ms(c['macro_f1'])} | {ms(c['ece'])} | "
                 f"{ms(c['log_loss_temp_scaled'])} | {ms(c['ab_flip_rate'], 3)} |")
    L += ["", "## Paired comparisons (same validation rows, prompt-grouped bootstrap)", "",
          "Gain = how much LOWER the log loss is for the first configuration. "
          "If the interval contains 0 the difference is not distinguishable from noise.", "",
          "| Comparison | Log-loss gain | 95% interval | Note |", "|---|---:|---|---|"]
    for lbl, v in out["paired"].items():
        L.append(f"| {lbl} | {v['log_loss_gain']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                 f"{v.get('note', '')} |")
    if baselines:
        L += ["", "## Context: the team's non-LLM baselines (same validation set)", "",
              "| Model | Variant | Log loss | Accuracy | Macro F1 |", "|---|---|---:|---:|---:|"]
        for r in baselines["rows"]:
            if r.get("log_loss") is not None:
                L.append(f"| {r['model']} | {r.get('variant', '')} | {r['log_loss']:.4f} | "
                         f"{r['accuracy']:.4f} | {r['macro_f1'] if r['macro_f1'] is None else round(r['macro_f1'], 4)} |")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
