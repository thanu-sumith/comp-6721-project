"""Frozen sentence embeddings + classifier (proposal section 4, "Frozen representations").

Prompt and each response are embedded with a frozen sentence encoder (default
sentence-transformers/all-MiniLM-L6-v2). Long texts are split into chunks of <= `--chunk-chars`
characters and the chunk embeddings are mean-pooled, so no text is dropped.

Features per row: [e(A), e(B), e(A)-e(B), e(A)*e(B), e(prompt)*(e(A)-e(B))].
The first version of this experiment fed an unscaled 2,307-dim block to a fixed C = 1 logistic
regression and scored ABOVE the class prior. This version fixes the two causes:
  1. StandardScaler on the features (fit on TRAIN only);
  2. C selected by prompt-grouped CV INSIDE TRAIN (same protocol as the baselines), not fixed.
It also supports swap augmentation + swap-averaging (--variant swapaug), like every other model.

Usage
  pip install sentence-transformers          # CPU is fine for MiniLM but slow (~1-2 h); GPU ~10 min
  python scripts/run_embeddings.py --variant swapaug --seeds 42 43 44
  python scripts/run_embeddings.py --synthetic-encoder ...    # pipeline test only, no model download
Embeddings are cached in data/cache/ (git-ignored) so reruns are fast.
Outputs: results/predictions/embeddings__<variant>__seed<k>__validation.npz (picked up by
run_calibration.py / run_risk_coverage.py) and results/metrics/embeddings_<variant>_validation.json.
The local test partition is never scored.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_split, pred_path, save_predictions, write_json  # noqa: E402
from src.metrics import bootstrap_log_loss_ci, normalize, summarize  # noqa: E402
from src.models import SWAP_PERM, swap_labels  # noqa: E402

GRID = [0.001, 0.01, 0.1]
CLASSIFIERS = ["lr", "mlp", "lgbm"]


def chunks(text, size):
    text = text or ""
    return [text[i:i + size] for i in range(0, max(len(text), 1), size)] or [""]


class Encoder:
    def __init__(self, name, chunk_chars, synthetic=False, batch=64):
        self.name, self.chunk_chars, self.synthetic, self.batch = name, chunk_chars, synthetic, batch
        if not synthetic:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(name)
            self.dim = self.model.get_sentence_embedding_dimension()
        else:
            self.dim = 32

    def _fake(self, t):  # deterministic, text-dependent; ONLY for testing the pipeline
        r = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
        v = r.normal(size=self.dim)
        v[0] += np.log1p(len(t))
        return v

    def encode_texts(self, texts):
        flat, owner = [], []
        for i, t in enumerate(texts):
            for c in chunks(t, self.chunk_chars):
                flat.append(c); owner.append(i)
        if self.synthetic:
            emb = np.stack([self._fake(t) for t in flat])
        else:
            emb = self.model.encode(flat, batch_size=self.batch, show_progress_bar=True,
                                    convert_to_numpy=True, normalize_embeddings=True)
        owner = np.asarray(owner)
        out = np.zeros((len(texts), emb.shape[1]), dtype=np.float32)
        np.add.at(out, owner, emb)
        out /= np.bincount(owner, minlength=len(texts))[:, None]
        return out


def design(P, A, B, swap=False):
    a, b = (B, A) if swap else (A, B)
    return np.hstack([a, b, a - b, a * b, P * (a - b)])


def make_classifier(kind, C, seed):
    """lr: logistic regression (C = inverse regularisation). mlp: small MLP (C -> L2 alpha = 1/C).
    lgbm: LightGBM if installed, else scikit-learn HistGradientBoosting (C ignored)."""
    if kind == "lr":
        return LogisticRegression(C=C, max_iter=500, random_state=seed)
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(128,), alpha=1.0 / C, early_stopping=True,
                             max_iter=60, random_state=seed)
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8,
                              colsample_bytree=0.3, random_state=seed, verbose=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=seed)


def fit_predict(Xtr_parts, y, Xte_parts, C, swap_aug, seed, classifier="lr"):
    P, A, B = Xtr_parts
    X = design(P, A, B)
    yy = y
    if swap_aug:
        X = np.vstack([X, design(P, A, B, swap=True)])
        yy = np.concatenate([y, swap_labels(y)])
    sc = StandardScaler().fit(X)
    clf = make_classifier(classifier, C, seed).fit(sc.transform(X), yy)
    Pt, At, Bt = Xte_parts
    p = clf.predict_proba(sc.transform(design(Pt, At, Bt)))
    if swap_aug:
        p = 0.5 * (p + clf.predict_proba(sc.transform(design(Pt, At, Bt, swap=True)))[:, SWAP_PERM])
    return normalize(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--cache", default=str(ROOT / "data/cache"))
    ap.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--chunk-chars", type=int, default=1000)
    ap.add_argument("--variant", choices=["plain", "swapaug"], default="swapaug")
    ap.add_argument("--classifier", choices=CLASSIFIERS, default="lr",
                    help="lr / mlp / lgbm (proposal: logistic regression, LightGBM or a small MLP)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--synthetic-encoder", action="store_true", help="pipeline test only")
    args = ap.parse_args()
    results, swap = Path(args.results), args.variant == "swapaug"

    df, fingerprint, split = load_split(args.data, args.splits)
    y = df.label.to_numpy()
    tr, va = (split == "train").to_numpy(), (split == "validation").to_numpy()
    tag = "synthetic" if args.synthetic_encoder else args.encoder.split("/")[-1]
    cache = Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    cpath = cache / f"emb_{tag}_{args.chunk_chars}_{fingerprint[:12]}.npz"
    if cpath.exists():
        z = np.load(cpath); P, A, B = z["P"], z["A"], z["B"]
    else:
        enc = Encoder(args.encoder, args.chunk_chars, args.synthetic_encoder)
        P, A, B = (enc.encode_texts(df[c].tolist())
                   for c in ["prompt_text", "response_a_text", "response_b_text"])
        np.savez_compressed(cpath, P=P, A=A, B=B)

    itr, iva = np.where(tr)[0], np.where(va)[0]
    groups_tr = df.prompt_group.to_numpy()[tr]
    # ---- train-only grouped CV for C -------------------------------------------------------
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(itr, y[itr], groups_tr))
    table, best, best_ll = {}, GRID[0], np.inf
    for C in (GRID if args.classifier != "lgbm" else [1.0]):
        lls = []
        for fi, ei in folds:
            p = fit_predict((P[itr[fi]], A[itr[fi]], B[itr[fi]]), y[itr[fi]],
                            (P[itr[ei]], A[itr[ei]], B[itr[ei]]), C, swap, 42, args.classifier)
            lls.append(float(-np.log(p[np.arange(len(ei)), y[itr[ei]]]).mean()))
        table[str(C)] = float(np.mean(lls))
        print(f"  C={C:<6} train-CV log loss {table[str(C)]:.5f}")
        if table[str(C)] < best_ll:
            best, best_ll = C, table[str(C)]
    # ---- final fit on train, score validation ---------------------------------------------
    runs = []
    for seed in args.seeds:
        p = fit_predict((P[itr], A[itr], B[itr]), y[itr], (P[iva], A[iva], B[iva]), best, swap, seed, args.classifier)
        save_predictions(pred_path(results, f"embeddings{args.classifier if args.classifier != 'lr' else ''}", args.variant, seed),
                         df.id.to_numpy()[va], p, y[va])
        s = summarize(y[va], p)
        s["log_loss_ci95"] = bootstrap_log_loss_ci(y[va], p, df.prompt_group.to_numpy()[va])
        runs.append(s)
        print(f"embeddings/{args.variant} C={best} seed {seed}  LL {s['log_loss']:.5f}  acc {s['accuracy']:.4f}")
    lls = [r["log_loss"] for r in runs]
    write_json(results / "metrics" / f"embeddings{args.classifier if args.classifier != 'lr' else ''}_{args.variant}_validation.json", {
        "model": "embeddings" + ("" if args.classifier == "lr" else args.classifier), "classifier": args.classifier, "encoder": "synthetic (TEST ONLY)" if args.synthetic_encoder else args.encoder,
        "variant": args.variant, "chunk_chars": args.chunk_chars, "partition": "validation",
        "dataset_sha256": fingerprint, "selection": {"protocol": "train_only_grouped_cv_3fold", "grid": table,
                                                     "selected_C": best},
        "validation_metrics": runs[0], "log_loss_mean": float(np.mean(lls)),
        "log_loss_std": float(np.std(lls)), "seeds": args.seeds})
    print("Saved. Local test NOT scored.")


if __name__ == "__main__":
    main()
