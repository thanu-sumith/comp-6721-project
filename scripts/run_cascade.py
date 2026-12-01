"""E2 (proposal section 7): selective prediction and cascading.

(a) Risk-coverage for any model is in run_risk_coverage.py.
(b) CASCADE: a cheap model answers the pairs it is confident about, and the pairs it is unsure
    about are sent to a stronger model (e.g. numeric_hgb -> LoRA). For a confidence threshold
    t on the cheap model's top probability we report, on VALIDATION:
        fraction routed to the strong model, log loss, accuracy,
    plus the two endpoints (cheap only, strong only) and a random-routing control at the same
    routed fraction (so the gain from *choosing* hard cases is visible).
No retraining, no local test. Inputs are saved validation prediction files with identical ids.

Usage
  python scripts/run_cascade.py --cheap numeric_hgb__swapaug --strong lora__qlora
  (names are <model>__<variant>; seed defaults to 42)
Output: results/metrics/cascade_<cheap>_<strong>.json, results/figures/cascade_<cheap>_<strong>.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_predictions, write_json  # noqa: E402
from src.metrics import normalize  # noqa: E402


def stats(y, p):
    p = normalize(p)
    return (float(-np.log(p[np.arange(len(y)), y]).mean()), float((p.argmax(1) == y).mean()))


def cascade_curve(y, p_cheap, p_strong, n_points=21, seed=0):
    rng = np.random.default_rng(seed)
    conf = normalize(p_cheap).max(axis=1)
    rows = []
    for frac in np.linspace(0, 1, n_points):          # fraction routed to the strong model
        k = int(round(frac * len(y)))
        order = np.argsort(conf)                       # least confident first
        route = np.zeros(len(y), bool); route[order[:k]] = True
        mixed = np.where(route[:, None], p_strong, p_cheap)
        ll, acc = stats(y, mixed)
        rnd = np.zeros(len(y), bool); rnd[rng.permutation(len(y))[:k]] = True
        ll_r, acc_r = stats(y, np.where(rnd[:, None], p_strong, p_cheap))
        rows.append({"routed_fraction": float(frac), "threshold": float(conf[order[k - 1]]) if k else None,
                     "log_loss": ll, "accuracy": acc, "log_loss_random_routing": ll_r,
                     "accuracy_random_routing": acc_r})
    return rows


def load(results, name, seed):
    model, variant = name.split("__")
    return load_predictions(results / "predictions" / f"{model}__{variant}__seed{seed}__validation.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--cheap", required=True)
    ap.add_argument("--strong", required=True)
    ap.add_argument("--cheap-seed", type=int, default=42)
    ap.add_argument("--strong-seed", type=int, default=42)
    args = ap.parse_args()
    R = Path(args.results)
    ids_c, pc, yc = load(R, args.cheap, args.cheap_seed)
    ids_s, ps, ys = load(R, args.strong, args.strong_seed)
    order = {i: k for k, i in enumerate(ids_c)}
    if set(ids_c) != set(ids_s):
        raise SystemExit("The two prediction files do not cover the same validation ids.")
    ps = ps[np.argsort([order[i] for i in ids_s])]; ys = ys[np.argsort([order[i] for i in ids_s])]
    if not np.array_equal(yc, ys):
        raise SystemExit("Labels disagree between the two files.")
    rows = cascade_curve(yc, pc, ps)
    cheap_ll, strong_ll = rows[0]["log_loss"], rows[-1]["log_loss"]
    # cheapest operating point that keeps log loss within 0.002 of strong-only
    ok = [r for r in rows if r["log_loss"] <= strong_ll + 0.002]
    best = min(ok, key=lambda r: r["routed_fraction"]) if ok else None
    out = {"cheap": args.cheap, "strong": args.strong, "partition": "validation",
           "cheap_only": {"log_loss": cheap_ll, "accuracy": rows[0]["accuracy"]},
           "strong_only": {"log_loss": strong_ll, "accuracy": rows[-1]["accuracy"]},
           "cheapest_point_within_0.002_of_strong": best, "curve": rows}
    tag = f"{args.cheap}_{args.strong}"
    write_json(R / "metrics" / f"cascade_{tag}.json", out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = [r["routed_fraction"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.plot(f, [r["log_loss"] for r in rows], marker="o", label="route least-confident to strong")
    ax.plot(f, [r["log_loss_random_routing"] for r in rows], ls="--", label="random routing (control)")
    ax.set_xlabel("Fraction of pairs sent to the strong model"); ax.set_ylabel("Validation log loss")
    ax.legend(fontsize=8); ax.set_title("Cascade: " + args.cheap + " -> " + args.strong, fontsize=9)
    (R / "figures").mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(R / "figures" / f"cascade_{tag}.png", dpi=200)
    print(f"cheap only {cheap_ll:.5f} | strong only {strong_ll:.5f}")
    if best:
        print(f"routing {best['routed_fraction']:.0%} of pairs to the strong model reaches {best['log_loss']:.5f}")
    else:
        print("No cascade point gets within 0.002 of the strong model.")


if __name__ == "__main__":
    main()
