"""Select MiniLM classifier regularization using cached vectors and training-only CV."""
import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baseline import load_data, saved_split
from src.embedding_tuning import classifier, fit_checked, read_cached_documents, select_regularization
from src.embeddings import EmbeddingFeatures, validate_predictions
from src.experiment import pred_path, save_predictions, write_json
from src.metrics import bootstrap_log_loss_ci, reliability_figure, summarize
from src.models import class_prior_probs


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache/embeddings")
    parser.add_argument("--baseline-report", type=Path,
                        default=ROOT / "results/metrics/embeddings_minilm_chunkmean_validation.json")
    parser.add_argument("--results", type=Path, default=ROOT / "results/embedding_tuning")
    parser.add_argument("--grid", type=float, nargs="+", default=[.001, .01, .1, 1.])
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.results.exists() and any(p.is_file() for p in args.results.rglob("*")):
        raise FileExistsError("Use a fresh --results directory; existing experiments are preserved")
    started = time.monotonic()
    original = json.loads(args.baseline_report.read_text())
    expected_splits = original["split_files_sha256"]
    for name, digest in expected_splits.items():
        if sha(args.splits / name) != digest:
            raise ValueError("Split differs from the original embedding experiment")
    df, fingerprint = load_data(args.data)
    if fingerprint != original["dataset_sha256"]:
        raise ValueError("Dataset differs from the original embedding experiment")
    split = saved_split(df, fingerprint, args.splits)
    train = (split == "train").to_numpy()
    validation = (split == "validation").to_numpy()
    active = df.loc[train | validation].reset_index(drop=True)
    train_active, val_active = train[train | validation], validation[train | validation]
    configuration = original["encoder"]
    texts = active.prompt_text.tolist()+active.response_a_text.tolist()+active.response_b_text.tolist()
    vectors, tokens, chunks, cache = read_cached_documents(texts, args.cache, configuration)
    print(f"Reused {cache['unique_cache_hits']:,} unique cached embeddings; encoded 0 new texts", flush=True)
    n = len(active)
    features = EmbeddingFeatures(vectors[:n], vectors[n:2*n], vectors[2*n:])
    train_idx, val_idx = np.where(train_active)[0], np.where(val_active)[0]
    X_train = features.take(train_idx).design()
    y_train = active.label.to_numpy()[train_active]
    groups_train = active.prompt_group.to_numpy()[train_active]
    del texts, vectors
    gc.collect()
    provenance = {"dataset_sha256": fingerprint, "split_files_sha256": expected_splits,
                  "encoder": configuration, "cache": cache,
                  "selection_partition": "train", "local_test_scored": False,
                  "versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy", "joblib"]}}
    provenance["versions"]["python"] = platform.python_version()
    source_files = ["src/embedding_tuning.py", "scripts/tune_embeddings.py", "src/embeddings.py"]
    provenance["source_sha256"] = {p: sha(ROOT/p) for p in source_files}
    def progress(selection):
        write_json(args.results / "metrics/selection.json", {**provenance, "selection": selection})
    with threadpool_limits(limits=args.threads):
        best_C, selection = select_regularization(X_train, y_train, groups_train,
            args.grid, n_folds=args.folds, seed=args.seed, on_progress=progress)
        print(f"Selected C={best_C:g} using training CV only. Fitting on all {len(y_train):,} training rows", flush=True)
        model = fit_checked(classifier(best_C, args.seed), X_train, y_train)
        np.testing.assert_array_equal(model.classes_, [0, 1, 2])
        del X_train
        # Validation labels are first used after candidate selection and final fit.
        X_validation = features.take(val_idx).design()
        probabilities = model.predict_proba(X_validation)
    ids = active.id.to_numpy()[val_active]
    labels = active.label.to_numpy()[val_active]
    expected = df.loc[validation]
    validate_predictions(ids, probabilities, labels, expected.id.to_numpy(), expected.label.to_numpy())
    raw = summarize(labels, probabilities)
    raw["log_loss_ci95"] = bootstrap_log_loss_ci(labels, probabilities, expected.prompt_group.to_numpy())
    prior_probabilities = class_prior_probs(y_train, len(labels))
    prior = summarize(labels, prior_probabilities)
    variant = "minilm_chunkmean_tuned"
    output = pred_path(args.results, "embeddings", variant, args.seed)
    save_predictions(output, ids, probabilities, labels)
    model_path = args.results / "models" / f"embeddings__{variant}__seed{args.seed}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": model, "encoder": configuration, "swap_aug": False,
                 "selection": selection, "dataset_sha256": fingerprint,
                 "split_files_sha256": expected_splits}, model_path)
    figures = args.results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    reliability_figure(labels, {"class prior": prior_probabilities, "tuned embeddings": probabilities},
                       figures / "embeddings_tuned_reliability.png")
    report = {**provenance, "model": "embeddings", "variant": variant, "partition": "validation",
              "class_order": ["A wins", "B wins", "tie"], "seed": args.seed,
              "split_counts": {k: int(v) for k, v in split.value_counts().items()},
              "selection": selection, "encoder_frozen": True, "swap_aug": False,
              "classifier": {"C": best_C, "scaler_fit_rows": int(model[0].n_samples_seen_),
                             "iterations": model[-1].n_iter_.tolist(), "features": X_validation.shape[1]},
              "validation_metrics": raw, "original_validation_metrics": original["validation_metrics"],
              "class_prior_metrics": prior,
              "log_loss_improvement_over_original": original["validation_metrics"]["log_loss"]-raw["log_loss"],
              "predictions": str(output.relative_to(args.results)), "predictions_sha256": sha(output),
              "classifier_artifact": str(model_path.relative_to(args.results)),
              "elapsed_seconds": time.monotonic()-started,
              "limitations": original["limitations"] + [
                  "The validation set has been used in earlier development comparisons; these are development results.",
                  "The C grid was fixed before this run; no settings were chosen using validation scores."]}
    for name, digest in expected_splits.items():
        assert sha(args.splits / name) == digest
    write_json(args.results / "metrics/embeddings_minilm_chunkmean_tuned_validation.json", report)
    print(json.dumps({"selected_C": best_C, "validation": raw,
                      "original_raw_log_loss": original["validation_metrics"]["log_loss"]}, indent=2), flush=True)
    print(f"Saved separate tuning experiment to {args.results}; original results and local test unchanged", flush=True)


if __name__ == "__main__":
    main()
