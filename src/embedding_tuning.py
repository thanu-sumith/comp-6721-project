"""Read frozen embeddings without writes, then select classifier C inside train only."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def read_cached_documents(texts, cache_dir, configuration):
    """Require every text in the exact original cache; never download, encode or write."""
    signature = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / f"documents_{signature}.sqlite3"
    if not path.is_file():
        raise FileNotFoundError(f"Original embedding cache required: {path}")
    if not texts:
        raise ValueError("No texts supplied")
    keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
    found, missing = {}, []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as con:
        for key in dict.fromkeys(keys):
            row = con.execute("SELECT v, tokens, chunks FROM vectors WHERE key=?", (key,)).fetchone()
            if row is None:
                missing.append(key)
                continue
            vector = np.frombuffer(row[0], dtype="<f4").copy()
            if vector.shape != (configuration["dimension"],) or not np.isfinite(vector).all():
                raise ValueError("Invalid vector in original embedding cache")
            found[key] = (vector, int(row[1]), int(row[2]))
    if missing:
        raise ValueError(f"Cache is missing {len(missing)} unique texts; no encoding was attempted")
    return (np.stack([found[k][0] for k in keys]),
            np.array([found[k][1] for k in keys]),
            np.array([found[k][2] for k in keys]),
            {"cache_file": path.name, "unique_cache_hits": len(found),
             "new_texts_encoded": 0, "access": "read_only"})


def classifier(C, seed=42, max_iter=2000):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=float(C), max_iter=max_iter, solver="lbfgs", random_state=seed))


def fit_checked(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(X, y)


def select_regularization(X_train, y_train, prompt_groups, grid=(.001, .01, .1, 1.),
                          n_folds=3, seed=42, max_iter=2000, on_progress=None):
    """Fresh scaler+LR per candidate/fold. The API accepts training arrays only.

    Every candidate uses the same prompt-grouped folds. Selection minimizes the
    mean fold log loss; ties retain the first grid value. No validation metrics,
    calibration results, or local test examples participate in selection.
    """
    X, y, groups = np.asarray(X_train), np.asarray(y_train), np.asarray(prompt_groups)
    grid = [float(c) for c in grid]
    if not grid or len(set(grid)) != len(grid) or any(not np.isfinite(c) or c <= 0 for c in grid):
        raise ValueError("C grid must contain distinct, finite, positive values")
    if X.ndim != 2 or len(X) != len(y) or len(y) != len(groups) or not np.isfinite(X).all():
        raise ValueError("Training features, labels and groups must be finite and aligned")
    if n_folds < 2 or len(np.unique(groups)) < n_folds or set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("Need all three classes and enough prompt groups for the requested folds")
    folds = list(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(X, y, groups))
    fold_info = []
    for i, (fit_i, eval_i) in enumerate(folds):
        if set(groups[fit_i]) & set(groups[eval_i]):
            raise ValueError("A prompt group crosses a training CV fold")
        if set(y[fit_i]) != {0, 1, 2}:
            raise ValueError("A training CV fold lacks a class")
        fold_info.append({"fold": i, "fit_rows": len(fit_i), "evaluation_rows": len(eval_i),
                          "prompt_group_overlap": 0,
                          "evaluation_indices_sha256": hashlib.sha256(
                              np.asarray(eval_i, dtype="<i8").tobytes()).hexdigest()})
    report = {"protocol": f"train_only_grouped_cv_{n_folds}fold", "metric": "log_loss",
              "grid": grid, "seed": seed, "training_rows": len(y), "folds": fold_info,
              "scaler_fit": "training portion of each fold only", "candidates": [], "complete": False}
    best_C, best_loss = None, float("inf")
    for C in grid:
        candidate = {"C": C, "folds": []}
        report["candidates"].append(candidate)
        for fold, (fit_i, eval_i) in enumerate(folds):
            started = time.monotonic()
            model = fit_checked(classifier(C, seed, max_iter), X[fit_i], y[fit_i])
            np.testing.assert_array_equal(model.classes_, [0, 1, 2])
            probabilities = model.predict_proba(X[eval_i])
            loss = float(log_loss(y[eval_i], probabilities, labels=[0, 1, 2]))
            candidate["folds"].append({"fold": fold, "log_loss": loss,
                "scaler_fit_rows": int(model[0].n_samples_seen_),
                "iterations": model[-1].n_iter_.tolist(), "seconds": time.monotonic()-started})
            print(f"C={C:g}, fold {fold+1}/{n_folds}: train-CV log loss {loss:.6f}", flush=True)
            if on_progress is not None:
                on_progress(report)
        candidate["mean_log_loss"] = float(np.mean([f["log_loss"] for f in candidate["folds"]]))
        candidate["std_log_loss"] = float(np.std([f["log_loss"] for f in candidate["folds"]]))
        if candidate["mean_log_loss"] < best_loss:
            best_C, best_loss = C, candidate["mean_log_loss"]
        print(f"C={C:g}: mean train-CV log loss {candidate['mean_log_loss']:.6f}", flush=True)
        if on_progress is not None:
            on_progress(report)
    report.update({"selected_C": best_C, "selected_mean_log_loss": best_loss, "complete": True})
    if on_progress is not None:
        on_progress(report)
    return best_C, report
