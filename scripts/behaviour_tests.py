"""Input-change (counterfactual) tests for a trained pairwise DeBERTa.

Each test changes ONE thing about the validation inputs, re-scores the same rows
with the frozen trained model, and measures how predictions move. Nothing is
retrained and the local test partition is never touched.

Tests (same fixed random subset of validation rows for every model):
  original        unchanged inputs (reference)
  no_prompt       prompt removed; both answers kept
  wrong_prompt    each pair gets another row's prompt
  pad_shorter     neutral filler appended to the shorter answer until it is the longer one
  shuffle_words   word order scrambled inside each answer
  identical       answer B replaced by a copy of answer A (ideal: tie, P(A) = P(B))

    python scripts/behaviour_tests.py --run results/deberta_pairwise --tag deberta_pairwise
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_split, write_json
from src.features import extract
from src.pairwise_deberta import SiameseDataset, SiamesePreferenceModel, collate, tokenize_sides

FILLER = ("This response provides additional context and general background information "
          "related to the topic described above. ")
TESTS = ["original", "no_prompt", "wrong_prompt", "pad_shorter", "shuffle_words", "identical"]


def perturb(frame, test, rng):
    f = frame.copy()
    if test == "no_prompt":
        f["prompt_text"] = ""
    elif test == "wrong_prompt":
        perm = np.roll(np.arange(len(f)), 1 + rng.integers(len(f) - 1))  # a derangement
        f["prompt_text"] = f.prompt_text.to_numpy()[perm]
    elif test == "pad_shorter":
        a, b = f.response_a_text.tolist(), f.response_b_text.tolist()
        for i in range(len(f)):
            la, lb = len(a[i].split()), len(b[i].split())
            short, long_ = (0, lb) if la < lb else (1, la)
            text = a[i] if short == 0 else b[i]
            need = max(long_ - len(text.split()), 0) + 40
            pad = " " + (FILLER * (need // len(FILLER.split()) + 1))
            if short == 0:
                a[i] = text + pad
            else:
                b[i] = text + pad
        f["response_a_text"], f["response_b_text"] = a, b
        f["padded_side"] = [0 if len(x.split()) < len(y.split()) else 1 for x, y in
                            zip(frame.response_a_text, frame.response_b_text)]
    elif test == "shuffle_words":
        def shuf(t):
            w = t.split(); rng.shuffle(w); return " ".join(w)
        f["response_a_text"] = f.response_a_text.map(shuf)
        f["response_b_text"] = f.response_b_text.map(shuf)
    elif test == "identical":
        f["response_b_text"] = f.response_a_text
    return f


def score(model, tok, frame, test, cfg, mu, sd, smu, ssd, use_features, device, batch):
    tokens, _ = tokenize_sides(frame, tok, ROOT / "data/cache/deberta_tokens",
        {"model": cfg["model"], "revision": cfg["revision"], "policy": cfg["policy"] + f"+behaviour:{test}",
         "dataset_sha256": cfg["dataset_sha256"], "max_length": cfg["max_length_per_side"], "prompt_cap": cfg["prompt_cap"]})
    fa, fb, sh = extract(frame)
    fa, fb, sh = (fa - mu) / sd, (fb - mu) / sd, (sh - smu) / ssd
    if not use_features:
        fa, fb, sh = np.zeros_like(fa), np.zeros_like(fb), np.zeros_like(sh)
    data = SiameseDataset(tokens, np.arange(len(frame)), fa, fb, sh, frame.label.to_numpy())
    order = np.argsort(-data.lengths(), kind="stable")
    out = []
    model.eval()
    with torch.inference_mode():
        for s in range(0, len(order), batch):
            b = collate([data[i] for i in order[s:s + batch]], tok.pad_token_id)
            logits = model(**{k: v.to(device) for k, v in b.items() if k != "labels"})
            out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    p = np.empty((len(order), 3)); p[order] = np.concatenate(out)
    return p / p.sum(1, keepdims=True)


def ll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))


def boot_ci(x, rng, n=1000):
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="training results dir with run_config.json and model.pt")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tests", nargs="*", default=TESTS)
    args = ap.parse_args()
    cfg = json.loads((args.run / "run_config.json").read_text())
    df, fp, split = load_split()
    rng = np.random.default_rng(0)  # same subset for every model
    val_rows = np.flatnonzero((split == "validation").to_numpy())
    subset = np.sort(rng.choice(val_rows, size=min(args.rows, len(val_rows)), replace=False))
    frame = df.iloc[subset].reset_index(drop=True)
    y = frame.label.to_numpy()
    train = df.loc[split == "train"]
    fa_t, fb_t, sh_t = extract(train)
    both = np.vstack([fa_t, fb_t]); mu, sd = both.mean(0), both.std(0) + 1e-6
    smu, ssd = sh_t.mean(0), sh_t.std(0) + 1e-6

    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], cache_dir=str(ROOT / "data/cache/huggingface"))
    enc = AutoModel.from_pretrained(cfg["model"], revision=cfg["revision"], cache_dir=str(ROOT / "data/cache/huggingface"))
    model = SiamesePreferenceModel(enc, 16, 3)
    model.load_state_dict(torch.load(args.run / "model.pt", map_location="cpu", weights_only=True))
    model = model.to(args.device).float()

    out_path = ROOT / f"results/behaviour_tests/{args.tag}.json"
    report = json.loads(out_path.read_text()) if out_path.exists() else {}
    report.update({"run": str(args.run), "features": cfg.get("features", True),
                   "rows": len(y), "subset": "fixed random validation subset, numpy seed 0", "local_test_scored": False})
    report.setdefault("tests", {})
    probs = {}
    for test in ["original"] + [t for t in args.tests if t != "original"]:
        f = perturb(frame, test, np.random.default_rng(1))
        p = score(model, tok, f, test, cfg, mu, sd, smu, ssd, cfg.get("features", True), args.device, args.batch)
        probs[test] = p
        r = {"accuracy": float((p.argmax(1) == y).mean()), "log_loss": float(ll(p, y).mean()),
             "predicted_share_A_B_tie": np.bincount(p.argmax(1), minlength=3).astype(float).__truediv__(len(y)).tolist()}
        if test != "original":
            base = probs["original"]
            r["accuracy_change"] = r["accuracy"] - float((base.argmax(1) == y).mean())
            r["accuracy_change_ci95"] = boot_ci((p.argmax(1) == y).astype(float) - (base.argmax(1) == y), np.random.default_rng(2))
            r["log_loss_change"] = r["log_loss"] - float(ll(base, y).mean())
            r["top_label_changed"] = float((p.argmax(1) != base.argmax(1)).mean())
        if test == "pad_shorter":
            side = f["padded_side"].to_numpy()
            before, after = base[np.arange(len(y)), side], p[np.arange(len(y)), side]
            r["mean_win_prob_of_padded_answer_before"] = float(before.mean())
            r["mean_win_prob_of_padded_answer_after"] = float(after.mean())
            r["padded_answer_became_predicted_winner"] = float(((p.argmax(1) == side) & (base.argmax(1) != side)).mean())
        if test == "identical":
            r["mean_tie_probability"] = float(p[:, 2].mean())
            r["max_abs_PA_minus_PB"] = float(np.abs(p[:, 0] - p[:, 1]).max())
            r["predicted_tie_share"] = float((p.argmax(1) == 2).mean())
        report["tests"][test] = r
        print(f"[{args.tag}] {test:14s} acc {r['accuracy']:.3f} ll {r['log_loss']:.3f} "
              + " ".join(f"{k}={v:.3f}" for k, v in r.items() if isinstance(v, float) and k not in ("accuracy", "log_loss")), flush=True)
        write_json(out_path, report)
    print("saved", out_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
