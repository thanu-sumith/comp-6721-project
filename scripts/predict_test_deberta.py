"""Write the latest DeBERTa's probabilities for the local TEST partition (no scoring).

This only saves predictions. It computes no test metric: the one-shot score is made
once, for the final blend, by scripts/run_local_test.py.

Before predicting the test rows it re-predicts a few hundred validation rows and checks
they match the saved validation predictions, so the loaded weights and features are
known to be the ones that produced the validation results.

    python scripts/predict_test_deberta.py --device mps
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_predictions, load_split, numeric_features, pred_path, save_predictions
from src.pairwise_deberta import SiameseDataset, SiamesePreferenceModel, collate, tokenize_sides


def predict(model, data, pad_id, device, batch):
    order = np.argsort(-data.lengths(), kind="stable")
    out = []
    model.eval()
    with torch.inference_mode():
        for s in range(0, len(order), batch):
            b = collate([data[i] for i in order[s:s + batch]], pad_id)
            logits = model(**{k: v.to(device) for k, v in b.items() if k != "labels"})
            out.append(torch.softmax(logits.float(), -1).cpu().numpy())
            if s // batch % 50 == 0:
                print(f"  {min(s + batch, len(order)):,}/{len(order):,} rows", flush=True)
            if device == "mps" and s // batch % 50 == 0:
                torch.mps.empty_cache()
    p = np.empty((len(order), 3))
    p[order] = np.concatenate(out)
    return p / p.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=ROOT / "results/deberta_pairwise")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--check-rows", type=int, default=256)
    args = ap.parse_args()
    cfg = json.loads((args.run / "run_config.json").read_text())
    started = time.monotonic()

    df, fingerprint, split = load_split()
    if fingerprint != cfg["dataset_sha256"]:
        raise SystemExit("Dataset differs from the one the model was trained on.")
    feats = numeric_features(df, fingerprint)
    train_rows = np.flatnonzero((split == "train").to_numpy())
    both = np.vstack([feats.FA[train_rows], feats.FB[train_rows]])  # train statistics only, as in training
    mu, sd = both.mean(0), both.std(0) + 1e-6
    smu, ssd = feats.shared[train_rows].mean(0), feats.shared[train_rows].std(0) + 1e-6
    fa, fb, sh = (feats.FA - mu) / sd, (feats.FB - mu) / sd, (feats.shared - smu) / ssd
    if not cfg.get("features", True):
        fa, fb, sh = np.zeros_like(fa), np.zeros_like(fb), np.zeros_like(sh)

    cache = ROOT / "data/cache/huggingface"
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], cache_dir=str(cache))
    enc = AutoModel.from_pretrained(cfg["model"], revision=cfg["revision"], cache_dir=str(cache))
    model = SiamesePreferenceModel(enc, fa.shape[1], sh.shape[1])
    model.load_state_dict(torch.load(args.run / "model.pt", map_location="cpu", weights_only=True))
    model = model.to(args.device).float()

    def run_on(rows, tag):
        frame = df.iloc[rows].reset_index(drop=True)
        tokens, _ = tokenize_sides(frame, tok, ROOT / "data/cache/deberta_tokens", {
            "model": cfg["model"], "revision": cfg["revision"], "policy": cfg["policy"] + f"+{tag}",
            "dataset_sha256": fingerprint, "max_length": cfg["max_length_per_side"], "prompt_cap": cfg["prompt_cap"]})
        data = SiameseDataset(tokens, np.arange(len(rows)), fa[rows], fb[rows], sh[rows], frame.label.to_numpy())
        return frame, predict(model, data, tok.pad_token_id, args.device, args.batch)

    # 1. Consistency check against the saved validation predictions.
    v_ids, v_probs, _ = load_predictions(args.run / cfg.get("predictions", "predictions/deberta__siamese_len512__seed%d__validation.npz" % cfg["seed"]))
    pos = {i: k for k, i in enumerate(df.id.astype(str))}
    check = np.array(sorted(pos[i] for i in np.asarray(v_ids).astype(str)[:args.check_rows]))
    frame, p = run_on(check, f"check{len(check)}")
    saved = dict(zip(np.asarray(v_ids).astype(str), v_probs))
    ref = np.stack([saved[i] for i in frame.id.astype(str)])
    diff = float(np.abs(p - ref).max())
    agree = float((p.argmax(1) == ref.argmax(1)).mean())
    print(f"validation check on {len(check)} rows: max |p - saved| = {diff:.4f}, top label agreement {agree:.3f}", flush=True)
    if diff > 0.05 or agree < 0.97:
        raise SystemExit("Re-predicted validation rows do not match the saved predictions; not writing test predictions.")

    # 2. Test predictions (saved only; no metric is computed here).
    test_rows = np.flatnonzero((split == "test").to_numpy())
    frame, p = run_on(test_rows, "test")
    out = pred_path(args.run, "deberta", "siamese_len%d" % cfg["max_length_per_side"], cfg["seed"], partition="test")
    save_predictions(out, frame.id.to_numpy(), p, frame.label.to_numpy())
    meta = {"partition": "local_test", "rows": len(test_rows), "device": args.device, "precision": "float32",
            "validation_check": {"rows": len(check), "max_abs_prob_diff": diff, "top_label_agreement": agree},
            "metrics_computed": False, "seconds": round(time.monotonic() - started)}
    (args.run / "metrics/test_predictions.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("saved", out, meta, flush=True)


if __name__ == "__main__":
    main()
