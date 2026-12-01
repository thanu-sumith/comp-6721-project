"""Weeks 9-10: LoRA / QLoRA fine-tuning of a small decoder LLM (3-way classification head).

Trains on the TRAIN partition of the team's saved split, scores VALIDATION. The local test
partition is never touched. Covers three things from the proposal:
  * LoRA / QLoRA   (--load-4bit turns on QLoRA)
  * swap augmentation + swap-averaged inference   (--swap-aug / --no-swap-aug)
  * truncation-length ablation                    (--max-len 512 1024 2048 ...)

Examples (run from the repo root, after data/raw/train.csv and data/splits/ are in place):
  python scripts/run_lora.py --stats-only --max-len 512 1024 2048    # tokenizer only, no GPU
  python scripts/run_lora.py --model Qwen/Qwen2.5-0.5B --max-len 512 --max-train 2000 --max-val 1000
  python scripts/run_lora.py --model Qwen/Qwen2.5-1.5B --load-4bit --max-len 1024 --seed 42
  python scripts/run_lora.py --max-len 512 1024 2048 --no-swap-aug   # ablation without augmentation

Each run writes results/predictions/lora-<model>__<swapaug|plain>-len<L>__seed<k>__validation.npz
(keys ids, probs, y; plus probs_ab / probs_ba, the two presentation orders, for the position-bias
analysis) so scripts/run_calibration.py picks it up automatically, and
results/metrics/lora-<model>__<variant>__seed<k>.json with config, metrics and the training log.
Adapters go to data/cache/lora/ (Git-ignored).
"""
import os

# Must run before numpy/scipy are imported. With one OpenBLAS thread per CPU core (12 here),
# scipy/scikit-learn reserve enough memory on a RAM-limited Windows machine that the later
# GPU model load fails with a spurious "CUDA out of memory" or a native crash. Training runs
# on the GPU, so single-threaded CPU math costs nothing meaningful.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_split, pred_path, write_json  # noqa: E402
from src.llm_data import encode_split, subset_by_groups, truncation_stats  # noqa: E402
from src.metrics import bootstrap_log_loss_ci, summarize  # noqa: E402
from src.models import class_prior_probs  # noqa: E402


def cache_path(args, short):
    """Cache key: tokenizer, dataset hash, split hash and every data-selection option."""
    data = Path(args.data) if args.data else ROOT / "data" / "raw" / "train.csv"
    if not data.exists():
        raise FileNotFoundError(f"{data} not found. See README.md (Kaggle download).")
    splits = Path(args.splits) if args.splits else ROOT / "data" / "splits"
    parts = [data.read_bytes()]
    if (splits / "split_ids.csv").exists():
        parts.append((splits / "split_ids.csv").read_bytes())
    digest = hashlib.sha256(b"".join(hashlib.sha256(p).digest() for p in parts)).hexdigest()[:12]
    opts = f"L{max(args.max_len)}_f{args.train_frac}_t{args.max_train}_v{args.max_val}_s{args.seed}"
    return Path(args.cache_dir) / f"{short}__{digest}__{opts}.pkl"


def prepare(args, tok, cache):
    """Load the saved split, tokenise train/validation text and write the token cache."""
    df, fingerprint, split = load_split(args.data, args.splits)
    y = df.label.to_numpy()
    tr_idx, va_idx = np.where(split == "train")[0], np.where(split == "validation")[0]
    if args.train_frac < 1.0:
        tr_idx = tr_idx[subset_by_groups(df.prompt_group.to_numpy()[tr_idx], args.train_frac, args.seed)]
    if args.max_train:
        tr_idx = np.random.default_rng(args.seed).permutation(tr_idx)[:args.max_train]
    if args.max_val:
        va_idx = np.random.default_rng(0).permutation(va_idx)[:args.max_val]
    longest = max(args.max_len)
    t0 = time.time()
    enc_tr = encode_split(tok, df.prompt_text.to_numpy()[tr_idx], df.response_a_text.to_numpy()[tr_idx],
                          df.response_b_text.to_numpy()[tr_idx], longest)
    enc_va = encode_split(tok, df.prompt_text.to_numpy()[va_idx], df.response_a_text.to_numpy()[va_idx],
                          df.response_b_text.to_numpy()[va_idx], longest)
    print(f"tokenised {len(tr_idx)} train + {len(va_idx)} validation rows in {time.time() - t0:.0f}s",
          flush=True)
    d = {"enc_tr": enc_tr, "enc_va": enc_va, "y_tr": y[tr_idx], "y_va": y[va_idx],
         "ids_va": df.id.to_numpy()[va_idx], "groups_va": df.prompt_group.to_numpy()[va_idx],
         "fingerprint": fingerprint}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(d, f, protocol=4)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "cache" / "lora"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B", help="any 0.5-2B decoder on the Hub")
    ap.add_argument("--max-len", nargs="+", type=int, default=[1024],
                    help="token budget(s); several values run the truncation ablation")
    ap.add_argument("--prompt-cap", type=int, default=256, help="max prompt tokens")
    ap.add_argument("--tail-frac", type=float, default=0.0,
                    help="share of a truncated text kept from its END (0 = head only)")
    ap.add_argument("--swap-aug", dest="swap_aug", action="store_true", default=True)
    ap.add_argument("--no-swap-aug", dest="swap_aug", action="store_false")
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA (needs bitsandbytes + CUDA)")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false", default=True)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=4, help="micro-batch size")
    ap.add_argument("--accum", type=int, default=8, help="gradient accumulation (effective batch = bs*accum)")
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=1.0, help="share of TRAIN prompt groups")
    ap.add_argument("--max-train", type=int, default=None, help="cap train rows (smoke runs)")
    ap.add_argument("--max-val", type=int, default=None, help="cap validation rows (smoke runs)")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps")
    ap.add_argument("--stats-only", action="store_true",
                    help="tokenise and report truncation statistics, then exit (no model, no GPU)")
    ap.add_argument("--prepare-only", action="store_true",
                    help="tokenise the data into the cache and exit (run automatically when needed)")
    ap.add_argument("--refresh-cache", action="store_true", help="rebuild the token cache")
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "cache" / "lora_tokens"))
    args = ap.parse_args()
    results = Path(args.results)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    short = args.model.split("/")[-1].lower().replace("_", "-")
    name = f"lora-{short}"

    # The dataset is loaded and tokenised in a SEPARATE process that writes a token cache; the
    # training process only reads that cache. On an 8 GB Windows laptop, loading the parsed
    # dataframe in the same process as the GPU model made model loading crash (native access
    # violation / spurious CUDA OOM). Separate processes avoid it and cost nothing elsewhere.
    cache = cache_path(args, short)
    if args.prepare_only or args.stats_only:
        d = prepare(args, tok, cache)
    else:
        if args.refresh_cache or not cache.exists():
            cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--prepare-only"]
            print("Preparing token cache in a separate process ...", flush=True)
            subprocess.run(cmd, check=True)
        with open(cache, "rb") as f:
            d = pickle.load(f)
    if args.prepare_only:
        return
    enc_tr, enc_va, y_tr, y_va = d["enc_tr"], d["enc_va"], d["y_tr"], d["y_va"]
    ids_va, groups_va, fingerprint = d["ids_va"], d["groups_va"], d["fingerprint"]
    n_train, n_val = len(y_tr), len(y_va)
    print(f"train rows {n_train}  validation rows {n_val}  model {args.model}", flush=True)

    stats = [truncation_stats(enc_va, L, args.prompt_cap) for L in args.max_len]
    for s in stats:
        print("  truncation:", json.dumps({k: round(v, 3) for k, v in s.items()}))
    if args.stats_only:
        write_json(results / "metrics" / f"{name}__truncation_stats.json",
                   {"model": args.model, "split": "validation", "stats": stats})
        return

    import torch
    from src import lora

    prior_ll = summarize(y_va, class_prior_probs(y_tr, len(y_va)))["log_loss"]
    dtype = lora.pick_dtype(args.dtype)
    variant_base = "swapaug" if args.swap_aug else "plain"

    for L in args.max_len:
        variant = f"{variant_base}-len{L}"
        print(f"\n=== {name} / {variant} / seed {args.seed} ===", flush=True)
        model = lora.build_model(args.model, tok, dtype, args.load_4bit, args.lora_r, args.lora_alpha,
                                 args.lora_dropout, grad_ckpt=args.grad_ckpt)
        info = lora.trainable_summary(model)
        print(f"  trainable {info['trainable_params']:,} / {info['total_params']:,} parameters")
        t1 = time.time()
        log = lora.train(model, enc_tr, y_tr, tok.pad_token_id, L, args.prompt_cap, args.tail_frac,
                         args.epochs, args.lr, args.bs, args.accum, swap_aug=args.swap_aug,
                         seed=args.seed, amp_dtype=dtype, max_steps=args.max_steps)
        train_s = time.time() - t1
        kw = dict(pad_id=tok.pad_token_id, max_len=L, prompt_cap=args.prompt_cap,
                  tail_frac=args.tail_frac, bs=args.eval_bs, amp_dtype=dtype)
        p_ab = lora.predict(model, enc_va, swap=False, **kw)
        p_ba = lora.predict(model, enc_va, swap=True, **kw)
        # Swap-averaging at inference is part of the swap-aug variant; plain keeps A,B order only.
        probs = 0.5 * (p_ab + p_ba) if args.swap_aug else p_ab
        s = summarize(y_va, probs)
        s["log_loss_ci95"] = bootstrap_log_loss_ci(y_va, probs, groups_va)
        s_ab, s_ba = summarize(y_va, p_ab), summarize(y_va, p_ba)
        flips = float(np.mean(p_ab.argmax(1) != p_ba.argmax(1)))
        print(f"  val log loss {s['log_loss']:.5f} (prior {prior_ll:.5f})  acc {s['accuracy']:.4f}  "
              f"ECE {s['ece_top_label']:.4f}  A/B-order flip rate {flips:.3f}  "
              f"[order AB {s_ab['log_loss']:.5f} / BA {s_ba['log_loss']:.5f}]", flush=True)

        out = pred_path(results, name, variant, args.seed)
        np.savez_compressed(out, ids=np.asarray(ids_va).astype(str), probs=probs, y=y_va,
                            probs_ab=p_ab, probs_ba=p_ba)
        write_json(results / "metrics" / f"{name}__{variant}__seed{args.seed}.json", {
            "dataset_sha256": fingerprint, "partition": "validation", "model": args.model,
            "variant": variant, "seed": args.seed, "config": vars(args) | {"max_len": L},
            "n_train": int(n_train), "n_validation": int(n_val),
            "prior_log_loss": prior_ll, "improvement_over_prior": prior_ll - s["log_loss"],
            "summary": s, "order_AB": s_ab, "order_BA": s_ba, "ab_flip_rate": flips,
            "truncation": stats[args.max_len.index(L)], "train_seconds": train_s,
            "train_log": log, **info})
        try:
            model.save_pretrained(Path(args.out_dir) / f"{name}__{variant}__seed{args.seed}")
        except Exception as e:  # saving the adapter must never lose the metrics
            print("  (adapter not saved:", e, ")")
        del model
        torch.cuda.empty_cache()
    print("Saved predictions and metrics. Local test NOT scored.")


if __name__ == "__main__":
    main()
