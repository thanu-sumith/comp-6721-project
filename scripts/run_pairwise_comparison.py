"""Train an order-symmetric preference ensemble and evaluate on the fixed validation split."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baseline import load_data, saved_split
from src.calibration import crossfit_temperature
from src.embedding_tuning import classifier, fit_checked, read_cached_documents
from src.embeddings import EmbeddingFeatures, validate_predictions
from src.experiment import load_predictions, pred_path, save_predictions, write_json
from src.features import NumericFeatures, build_tfidf_with_vectorizer, extract, transform_tfidf
from src.metrics import normalize, summarize
from src.models import SWAP_PERM, PreferenceModel, swap_labels

SEED = 42
WORD = re.compile(r"\b\w+\b")
SENTENCE = re.compile(r"[.!?](?:\s|$)")
CODE = re.compile(r"```[\s\S]*?(?:```|$)")
PROMPT_TAGS = re.compile(r"\b(code|python|explain|write|list|summarize|math|translate|short|json|step|why)\b")
VERBIAGE = re.compile(r"\b(certainly|of course|let me know|hope this helps|in conclusion|it's important)\b")


def response_signals(text, prompt_words, prompt_numbers):
    words = WORD.findall(text.lower())
    count = max(1, len(words))
    unique = set(words)
    words_from_prompt = unique & prompt_words
    answer_numbers = {word for word in words if word.isdigit()}
    lines = [line for line in text.splitlines() if line.strip()]
    sentence_count = len(SENTENCE.findall(text))
    return [
        np.log1p(sentence_count), len(words) / max(1, sentence_count),
        sum(len(w) > 7 for w in words) / count,
        sum(w.isdigit() for w in words) / count,
        len(prompt_numbers & answer_numbers) / max(1, len(prompt_numbers)),
        np.log1p(len(answer_numbers - prompt_numbers)),
        len(words_from_prompt) / max(1, len(unique)),
        len(set(zip(words, words[1:]))) / max(1, count - 1),
        1 - len(set(lines)) / max(1, len(lines)) if lines else 0,
        sum(len(block) for block in CODE.findall(text)) / max(1, len(text)),
        sum(c.isalpha() and not c.isascii() for c in text) / max(1, len(text)),
        np.log1p(len(VERBIAGE.findall(text.lower()))),
        int(bool(text) and text.rstrip().endswith((".", "?", "!", "```"))),
    ]


def enriched_features(frame, base, embeddings, token_counts):
    prompts, answers_a, answers_b = [], [], []
    for prompt, a, b in zip(frame.prompt_text, frame.response_a_text, frame.response_b_text):
        words = set(WORD.findall(prompt.lower()))
        numbers = {word for word in words if word.isdigit()}
        prompts.append([np.log1p(len(numbers)), np.log1p(len(PROMPT_TAGS.findall(prompt.lower())))])
        answers_a.append(response_signals(a, words, numbers))
        answers_b.append(response_signals(b, words, numbers))
    p, a, b = embeddings.prompt, embeddings.a, embeddings.b
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)
    n = len(frame)
    return NumericFeatures(
        np.column_stack([base.FA, answers_a, dot(p, a), np.log1p(token_counts[n:2*n])]),
        np.column_stack([base.FB, answers_b, dot(p, b), np.log1p(token_counts[2*n:])]),
        np.column_stack([base.shared, prompts, dot(a, b)]),
    )


def paired_fit(model, ab, ba, y):
    return model.fit(np.concatenate([ab, ba]), np.concatenate([y, swap_labels(y)]))


def paired_predict(model, ab, ba):
    if not np.array_equal(model.classes_, [0, 1, 2]):
        raise ValueError("Unexpected classifier label order")
    return normalize((model.predict_proba(ab) + model.predict_proba(ba)[:, SWAP_PERM]) / 2)


def tree(leaves, iterations):
    return HistGradientBoostingClassifier(
        learning_rate=0.04, max_iter=iterations, max_leaf_nodes=leaves,
        min_samples_leaf=80, l2_regularization=3, random_state=SEED,
        early_stopping=False,
    )


def select_tree(features, labels, folds):
    ab, ba = prepare_views(features)
    candidates = []
    for leaves, iterations in [(15, 240), (31, 320), (63, 400)]:
        losses = []
        for fit, holdout in folds:
            model = paired_fit(tree(leaves, iterations), ab[fit], ba[fit], labels[fit])
            probs = paired_predict(model, ab[holdout], ba[holdout])
            losses.append(float(log_loss(labels[holdout], probs, labels=[0, 1, 2])))
        candidates.append({
            "leaves": leaves, "iterations": iterations,
            "fold_log_loss": losses, "mean_log_loss": float(np.mean(losses)),
        })
        print(f"Train-only CV: {leaves} leaves, {iterations} rounds, mean loss {np.mean(losses):.6f}", flush=True)
    best = min(candidates, key=lambda row: row["mean_log_loss"])
    return tree(best["leaves"], best["iterations"]), candidates


def specialist_predictions(train, target, y, emb_train, emb_target):
    # Fit the vocabulary/IDF using only this fold's fitting rows.
    tf_train, vectorizer = build_tfidf_with_vectorizer(
        train, np.ones(len(train), dtype=bool), max_features=25000
    )
    tf_target = transform_tfidf(vectorizer, target)
    lexical = PreferenceModel("tfidf_lr", seed=SEED, C=0.3, swap_aug=True).fit(tf_train, y)
    emb_model = classifier(0.001, SEED)
    a, b = emb_train.design(), emb_train.design(swap=True)
    fit_checked(emb_model, np.concatenate([a, b]), np.concatenate([y, swap_labels(y)]))
    return np.column_stack([
        lexical.predict_proba(tf_target),
        paired_predict(emb_model, emb_target.design(), emb_target.design(swap=True)),
    ]), (lexical, vectorizer, emb_model)


def prepare_views(features, specialists=None):
    a, b = features.design(), features.design(swap=True)
    if specialists is None:
        return a, b
    return (
        np.column_stack([a, specialists]),
        np.column_stack([b, specialists[:, [1, 0, 2, 4, 3, 5]]]),
    )


def fit_stack(train, val, labels, training_features, training_embeddings, validation_embeddings, folds):
    crossfit = np.full((len(train), 6), np.nan)
    fold_rows = []
    for fit, holdout in folds:
        if np.isfinite(crossfit[holdout]).any():
            raise ValueError("Training cross-fit folds overlap")
        crossfit[holdout], _ = specialist_predictions(
            train.iloc[fit], train.iloc[holdout], labels[fit],
            training_embeddings.take(fit), training_embeddings.take(holdout),
        )
        fold_rows.append({"fit": len(fit), "held_out": len(holdout)})
        print(f"Finished specialist fold {len(fold_rows)}/{len(folds)}", flush=True)
    if not np.isfinite(crossfit).all():
        raise ValueError("Missing held-out training predictions")
    stacked = paired_fit(tree(15, 240), *prepare_views(training_features, crossfit), labels)
    specialists, fitted = specialist_predictions(
        train, val, labels, training_embeddings, validation_embeddings,
    )
    return stacked, specialists, fitted, fold_rows


def differences(y, p, baseline, groups, draws=1000):
    rng = np.random.default_rng(SEED)
    inv = np.unique(groups, return_inverse=True)[1]
    n = np.bincount(inv)
    i = np.arange(len(y))
    measures = {
        "accuracy_delta": (p.argmax(1) == y).astype(float) - (baseline.argmax(1) == y),
        "log_loss_gain": np.log(p[i, y]) - np.log(baseline[i, y]),
    }
    output = {}
    samples = rng.integers(0, len(n), size=(draws, len(n)))
    counts = n[samples].sum(axis=1)
    for key, values in measures.items():
        totals = np.bincount(inv, weights=values)
        boot = totals[samples].sum(axis=1) / counts
        output[key] = {"point": float(values.mean()), "prompt_bootstrap_95": np.quantile(boot, [.025, .975]).tolist()}
    return output


def score_candidate(results, name, y, ids, groups, probs, baseline, swap_difference):
    validate_predictions(ids, probs, y, ids, y)
    calibrated, temperatures = crossfit_temperature(y, probs, groups)
    matrix = np.bincount(y * 3 + probs.argmax(1), minlength=9).reshape(3, 3)
    path = pred_path(results, "pairwise", name, SEED)
    save_predictions(path, ids, probs, y)
    scores = summarize(y, probs)
    print(f"{name}: accuracy {scores['accuracy']:.2%}, loss {scores['log_loss']:.6f}", flush=True)
    return {
        "raw": scores, "calibrated": summarize(y, calibrated), "temperatures": temperatures,
        "confusion_matrix": matrix.tolist(), "class_recall": (matrix.diagonal() / matrix.sum(axis=1)).tolist(),
        "maximum_swap_probability_difference": swap_difference,
        "paired_vs_baseline": differences(y, probs, baseline, groups),
        "predictions": str(path.relative_to(results)),
    }


def blend_saved_lora(results, val, fingerprint):
    path = results / "metrics/comparison.json"
    report = json.loads(path.read_text())
    if report["dataset_sha256"] != fingerprint:
        raise ValueError("Saved comparison used a different dataset")
    ids, labels, groups = val.id.to_numpy(), val.label.to_numpy(), val.prompt_group.to_numpy()
    saved = {}
    for name in ("baseline_seed42", "stacked"):
        file_ids, probs, file_labels = load_predictions(results / report["models"][name]["predictions"])
        validate_predictions(file_ids, probs, file_labels, ids, labels)
        saved[name] = probs
    lora = []
    for seed in (42, 43, 44):
        stem = f"lora-qwen2.5-0.5b__swapaug-len512__seed{seed}"
        source = json.loads((ROOT / f"results/metrics/{stem}.json").read_text())
        if source["dataset_sha256"] != fingerprint:
            raise ValueError("Saved LoRA used a different dataset")
        with np.load(ROOT / f"results/predictions/{stem}__validation.npz", allow_pickle=False) as archive:
            averaged = (archive["probs_ab"] + archive["probs_ba"]) / 2
            validate_predictions(archive["ids"], averaged, archive["y"], ids, labels)
            np.testing.assert_allclose(archive["probs"], averaged, atol=1e-6, rtol=0)
            lora.append(averaged)
    probs = normalize((saved["stacked"] + np.mean(lora, axis=0)) / 2)
    name = "stacked_lora_blend"
    report["models"][name] = score_candidate(
        results, name, labels, ids, groups, probs, saved["baseline_seed42"], None,
    )
    report["models"][name]["composition"] = {
        "stacked_weight": 0.5, "lora_weight": 0.5, "lora_seeds": [42, 43, 44],
        "selection": "fixed equal weights, with equal weight for each LoRA seed",
    }
    write_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/pairwise_comparison")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tune-trees", action="store_true",
                        help="Select enriched-tree capacity with prompt-grouped training folds.")
    parser.add_argument("--enriched-only", action="store_true", help="Skip the specialist stack.")
    parser.add_argument("--blend-saved-lora", action="store_true",
                        help="Evaluate an equal-weight blend using saved stacked and LoRA validation outputs.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.blend_saved_lora and args.results.exists() and any(args.results.iterdir()):
        raise FileExistsError("Use a fresh results directory")
    split_dir = ROOT / "data/splits"
    original = json.loads((ROOT / "results/metrics/embeddings_minilm_chunkmean_validation.json").read_text())
    for name, digest in original["split_files_sha256"].items():
        if hashlib.sha256((split_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Saved split differs from the original run: {name}")
    df, fingerprint = load_data()
    if fingerprint != original["dataset_sha256"]:
        raise ValueError("Dataset differs from the original run")
    split = saved_split(df, fingerprint, split_dir)
    frame = df.loc[split.isin(["train", "validation"])].reset_index(drop=True)
    train_idx = np.flatnonzero((split[split.isin(["train", "validation"])] == "train").to_numpy())
    eval_idx = np.flatnonzero((split[split.isin(["train", "validation"])] == "validation").to_numpy())
    train, val = frame.iloc[train_idx], frame.iloc[eval_idx]
    if args.blend_saved_lora:
        blend_saved_lora(args.results, val, fingerprint)
        return
    labels = train.label.to_numpy()
    groups = train.prompt_group.to_numpy()
    base = NumericFeatures(*extract(frame))
    all_texts = frame.prompt_text.tolist() + frame.response_a_text.tolist() + frame.response_b_text.tolist()
    vectors, counts, _, cache = read_cached_documents(
        all_texts, ROOT / "data/cache/embeddings", original["encoder"]
    )
    del all_texts
    size = len(frame)
    embeddings = EmbeddingFeatures(vectors[:size], vectors[size:2*size], vectors[2*size:])
    enriched = enriched_features(frame, base, embeddings, counts)
    print(f"Prepared train/validation features using {cache['unique_cache_hits']:,} cached texts", flush=True)

    with threadpool_limits(limits=args.threads):
        baseline = PreferenceModel("numeric_hgb", seed=SEED, swap_aug=True).fit(base.take(train_idx), labels)
        baseline_probs = baseline.predict_proba(base.take(eval_idx))
        folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(train_idx, labels, groups))
        if any(np.intersect1d(groups[fit], groups[holdout]).size for fit, holdout in folds):
            raise ValueError("A prompt group crosses training folds")
        train_features = enriched.take(train_idx)
        enhanced, selection = select_tree(train_features, labels, folds) if args.tune_trees else (tree(15, 240), [])
        enhanced = paired_fit(enhanced, *prepare_views(train_features), labels)
        print("Fitted baseline and enriched numerical model", flush=True)
        base_val = base.take(eval_idx)
        flipped_base = NumericFeatures(base_val.FB, base_val.FA, base_val.shared)
        evaluations = {"baseline_seed42": (baseline_probs, baseline.predict_proba(flipped_base))}
        candidates = [("enriched", enhanced, None)]
        fitted_models = {"enriched": enhanced}
        fold_rows = []
        if not args.enriched_only:
            stacked, specialists, fitted, fold_rows = fit_stack(
                train, val, labels, train_features, embeddings.take(train_idx), embeddings.take(eval_idx), folds,
            )
            candidates.append(("stacked", stacked, specialists))
            fitted_models.update(stacked=stacked, specialists=fitted)
        for name, model, meta in candidates:
            ab, ba = prepare_views(enriched.take(eval_idx), meta)
            evaluations[name] = (paired_predict(model, ab, ba), paired_predict(model, ba, ab))

    report = {"dataset_sha256": fingerprint, "split_files_sha256": original["split_files_sha256"],
              "seed": SEED, "train_rows": len(train), "validation_rows": len(val),
              "local_test_scored": False, "classes": ["A wins", "B wins", "tie"],
              "training_specialist_folds": fold_rows, "enriched_tree_selection": selection,
              "cache": cache, "models": {}}
    y, ids, val_groups = val.label.to_numpy(), val.id.to_numpy(), val.prompt_group.to_numpy()
    for name, (probs, swapped) in evaluations.items():
        np.testing.assert_allclose(probs, swapped[:, SWAP_PERM], atol=1e-12, rtol=0)
        report["models"][name] = score_candidate(
            args.results, name, y, ids, val_groups, probs, baseline_probs,
            float(np.max(np.abs(probs - swapped[:, SWAP_PERM]))),
        )
    write_json(args.results / "metrics/comparison.json", report)
    model_dir = args.results / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({**fitted_models, "encoder": original["encoder"], "dataset_sha256": fingerprint},
                model_dir / "ensemble.joblib")


if __name__ == "__main__":
    main()
