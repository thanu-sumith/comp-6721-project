"""E2-lite: selective prediction (abstain when uncertain) from EXISTING validation predictions.

For each saved validation prediction file, rank rows by confidence (max probability), keep the
top `coverage` fraction, and report error rate and log loss on the kept rows. Also reports the
area under the risk-coverage curve (AURC, lower is better) and the accuracy at 50% coverage.
No retraining and no local-test scoring; it needs only results/predictions/*__validation.npz.

Usage:  python scripts/run_risk_coverage.py
Output: results/metrics/risk_coverage.json, results/figures/risk_coverage.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_predictions, write_json  # noqa: E402
from src.metrics import normalize  # noqa: E402


def curve(y, p, n_points=50):
    p = normalize(p)
    order = np.argsort(-p.max(axis=1), kind="stable")
    err = (p.argmax(axis=1)[order] != y[order]).astype(float)
    nll = -np.log(p[order][np.arange(len(y)), y[order]])
    n = len(y)
    cov = np.linspace(0.1, 1.0, n_points)
    k = np.maximum((cov * n).astype(int), 1)
    risk = np.cumsum(err)[k - 1] / k
    ll = np.cumsum(nll)[k - 1] / k
    return cov, risk, ll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--seed", default="seed42")
    ap.add_argument("--skip", nargs="*", default=["class_prior"])
    args = ap.parse_args()
    results = Path(args.results)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    out = {}
    for path in sorted((results / "predictions").glob(f"*__{args.seed}__validation.npz")):
        model, variant = path.stem.split("__")[:2]
        if model in args.skip:
            continue
        _, p, y = load_predictions(path)
        cov, risk, ll = curve(y, p)
        i50 = int(np.argmin(abs(cov - 0.5)))
        out[f"{model}/{variant}"] = {
            "error_at_100pct_coverage": float(risk[-1]), "error_at_50pct_coverage": float(risk[i50]),
            "log_loss_at_50pct_coverage": float(ll[i50]), "aurc": float(np.sum((risk[1:] + risk[:-1]) / 2 * np.diff(cov))),
            "coverage": cov.tolist(), "risk": risk.tolist(), "log_loss": ll.tolist()}
        ax[0].plot(cov, risk, label=f"{model}/{variant}")
        ax[1].plot(cov, ll, label=f"{model}/{variant}")
        print(f"{model}/{variant:<8} error 100%: {risk[-1]:.4f}  50%: {risk[i50]:.4f}  AURC {out[f'{model}/{variant}']['aurc']:.4f}")
    if not out:
        raise SystemExit("No validation predictions found; run scripts/run_baselines.py first.")
    ax[0].set_xlabel("Coverage (fraction answered)"); ax[0].set_ylabel("Error rate on answered")
    ax[1].set_xlabel("Coverage (fraction answered)"); ax[1].set_ylabel("Log loss on answered")
    ax[0].set_title("Risk-coverage curve"); ax[1].set_title("Log loss vs coverage")
    ax[0].legend(fontsize=7)
    (results / "figures").mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(results / "figures" / "risk_coverage.png", dpi=200)
    write_json(results / "metrics" / "risk_coverage.json", {"partition": "validation", "models": out})
    print("Saved risk_coverage.json/.png")


if __name__ == "__main__":
    main()
