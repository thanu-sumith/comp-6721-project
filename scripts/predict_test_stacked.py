"""Write the saved stacked ensemble's probabilities for the local TEST partition (no scoring).

Uses the fitted models saved by scripts/run_pairwise_comparison.py
(results/pairwise_comparison/models/ensemble.joblib); nothing is refitted.
Test texts are embedded with the same pinned MiniLM encoder and configuration, into a
SEPARATE cache, so the original train/validation cache stays read-only.

Two checks run before any test prediction is written:
  1. re-encoding a sample of validation texts reproduces their cached vectors;
  2. re-predicting the whole validation partition reproduces the saved stacked predictions.
No test metric is computed here: the one-shot score is made by scripts/run_local_test.py.

    python scripts/predict_test_stacked.py
"""
import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_pairwise_comparison import enriched_features, paired_predict, prepare_views  # noqa: E402
from src.baseline import load_data, saved_split  # noqa: E402
from src.embedding_tuning import read_cached_documents  # noqa: E402
from src.embeddings import ChunkedEncoder, EmbeddingFeatures, cached_documents  # noqa: E402
from src.experiment import load_predictions, save_predictions, write_json  # noqa: E402
from src.features import NumericFeatures, extract, transform_tfidf  # noqa: E402

RESULTS = ROOT / "results/pairwise_comparison"


def stacked_probs(frame, vectors, counts, fitted):
    n = len(frame)
    emb = EmbeddingFeatures(vectors[:n], vectors[n:2 * n], vectors[2 * n:])
    base = NumericFeatures(*extract(frame))
    enriched = enriched_features(frame, base, emb, counts)
    lexical, vectorizer, emb_model = fitted["specialists"]
    specialists = np.column_stack([
        lexical.predict_proba(transform_tfidf(vectorizer, frame)),
        paired_predict(emb_model, emb.design(), emb.design(swap=True)),
    ])
    ab, ba = prepare_views(enriched, specialists)
    return paired_predict(fitted["stacked"], ab, ba)


def texts_of(frame):
    return frame.prompt_text.tolist() + frame.response_a_text.tolist() + frame.response_b_text.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--check-texts", type=int, default=300)
    args = ap.parse_args()
    started = time.monotonic()
    import torch
    torch.set_num_threads(args.threads)

    original = json.loads((ROOT / "results/metrics/embeddings_minilm_chunkmean_validation.json").read_text())
    configuration = original["encoder"]
    fitted = joblib.load(RESULTS / "models/ensemble.joblib")
    df, fingerprint = load_data()
    if fingerprint != fitted["dataset_sha256"] or fitted["encoder"] != configuration:
        raise SystemExit("Saved ensemble was fitted on a different dataset or encoder.")
    split = saved_split(df, fingerprint, ROOT / "data/splits")
    current = {p: version(p) for p in configuration["versions"] if p != "python"}
    current["python"] = platform.python_version()
    if current != configuration["versions"]:
        print("WARNING: package versions differ from the original encoder run:", current, flush=True)

    # Check 2 first (cheap): the saved models reproduce the saved validation predictions.
    val = df.loc[(split == "validation").to_numpy()].reset_index(drop=True)
    v_vec, v_cnt, _, _ = read_cached_documents(texts_of(val), ROOT / "data/cache/embeddings", configuration)
    p_val = stacked_probs(val, v_vec, v_cnt, fitted)
    ids, saved, _ = load_predictions(RESULTS / "predictions/pairwise__stacked__seed42__validation.npz")
    order = {i: k for k, i in enumerate(val.id.astype(str))}
    saved = saved[np.argsort([order[i] for i in np.asarray(ids).astype(str)])]
    val_diff = float(np.abs(p_val - saved).max())
    print(f"validation re-prediction: max |p - saved| = {val_diff:.2e}", flush=True)
    if val_diff > 1e-6:
        raise SystemExit("Saved ensemble does not reproduce the saved validation predictions.")

    encoder = ChunkedEncoder(configuration["revision"], configuration["max_tokens"], 64, args.device,
                             ROOT / "data/cache/huggingface", local_files_only=True)
    # Check 1: fresh encodings match the cached ones.
    sample = list(dict.fromkeys(texts_of(val)))[:args.check_texts]
    cached, _, _, _ = read_cached_documents(sample, ROOT / "data/cache/embeddings", configuration)
    fresh, _, _ = encoder.encode(sample)
    cos = float(np.min(np.einsum("ij,ij->i", cached, fresh)[np.linalg.norm(cached, axis=1) > 0]))
    print(f"encoder check on {len(sample)} validation texts: minimum cosine {cos:.6f}", flush=True)
    if cos < 0.9999:
        raise SystemExit("Fresh MiniLM encodings do not match the cached ones.")

    test = df.loc[(split == "test").to_numpy()].reset_index(drop=True)
    t_vec, t_cnt, _, cache_path = cached_documents(texts_of(test), encoder, ROOT / "data/cache/embeddings_test", configuration)
    p_test = stacked_probs(test, t_vec, t_cnt, fitted)
    out = RESULTS / "predictions/pairwise__stacked__seed42__test.npz"
    save_predictions(out, test.id.to_numpy(), p_test, test.label.to_numpy())
    write_json(RESULTS / "metrics/test_predictions.json", {
        "partition": "local_test", "rows": len(test), "models": "ensemble.joblib (no refitting)",
        "validation_reprediction_max_abs_diff": val_diff, "encoder_check_min_cosine": cos,
        "encoder_device": args.device, "test_embedding_cache": Path(cache_path).name,
        "metrics_computed": False, "seconds": round(time.monotonic() - started)})
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
