"""Fine-tune an order-symmetric (siamese) DeBERTa-v3 preference model.

Each answer is read with its prompt by one shared encoder; a symmetric head
compares the two. See src/pairwise_deberta.py. Fixed epoch budget, no
validation-based selection; validation is scored once at the end. The local
test partition is never touched.

    python scripts/train_pairwise_deberta.py --device mps --results results/deberta_pairwise
    python scripts/train_pairwise_deberta.py --results results/deberta_pairwise --resume
"""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.calibration import crossfit_temperature
from src.deberta import CLASS_NAMES, MODEL_NAME, MODEL_REVISION, atomic_json, full_precision_model, save_checkpoint
from src.embeddings import validate_predictions
from src.experiment import load_split, numeric_features, pred_path, save_predictions
from src.metrics import bootstrap_log_loss_ci, reliability_figure, summarize
from src.pairwise_deberta import (POLICY, SiameseDataset, SiamesePreferenceModel, collate,
                                  length_grouped_order, parameter_groups, tokenize_sides)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict(model, data, device, batch_size, pad_id, swap=False, fp16=False):
    model.eval()
    out = []
    order = np.argsort(-data.lengths(), kind="stable")  # length-sorted for speed, restored below
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            b = collate([data[i] for i in order[s:s + batch_size]], pad_id)
            if swap:  # feed B as the first side; logits come back in swapped order
                n = len(b["labels"])
                b["input_ids"] = torch.cat([b["input_ids"][n:], b["input_ids"][:n]])
                b["attention_mask"] = torch.cat([b["attention_mask"][n:], b["attention_mask"][:n]])
                b["fa"], b["fb"] = b["fb"], b["fa"]
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                logits = model(**{k: v.to(device) for k, v in b.items() if k != "labels"})
            p = torch.softmax(logits.float(), -1).cpu().numpy()
            out.append(p[:, [1, 0, 2]] if swap else p)
    probs = np.empty((len(order), 3))
    probs[order] = np.concatenate(out)
    return probs / probs.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/raw/train.csv")
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--model-cache", type=Path, default=ROOT / "data/cache/huggingface")
    ap.add_argument("--token-cache", type=Path, default=ROOT / "data/cache/deberta_tokens")
    ap.add_argument("--results", type=Path, default=ROOT / "results/deberta_pairwise")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2, help="pairs per microbatch (2x sequences)")
    ap.add_argument("--accumulation", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512, help="tokens per side (prompt + one answer)")
    ap.add_argument("--prompt-cap", type=int, default=96)
    ap.add_argument("--encoder-lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--layer-decay", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--no-features", action="store_true", help="ablation: text only, zero hand-crafted features")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true", help="CUDA only: mixed precision (fp32 weights, fp16 compute)")
    ap.add_argument("--checkpoint-every", type=int, default=200)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-train-rows", type=int, default=0, help="pilot only")
    ap.add_argument("--max-validation-rows", type=int, default=0, help="pilot only")
    ap.add_argument("--max-steps", type=int, default=0, help="pilot only")
    args = ap.parse_args()
    if args.results.exists() and any(args.results.iterdir()) and not args.resume:
        raise FileExistsError("Use --resume or a fresh --results directory to preserve prior runs")
    device = args.device
    if args.fp16 and device != "cuda":
        raise ValueError("--fp16 is only supported with --device cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Mac GPU unavailable; choose --device cpu explicitly")
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    started = time.monotonic()

    df, fingerprint, split = load_split(args.data, args.splits)
    feats = numeric_features(df, fingerprint)
    train_rows = np.flatnonzero((split == "train").to_numpy())
    val_rows = np.flatnonzero((split == "validation").to_numpy())
    if args.max_train_rows:
        train_rows = train_rows[:args.max_train_rows]
    if args.max_validation_rows:
        val_rows = val_rows[:args.max_validation_rows]
    pilot = bool(args.max_train_rows or args.max_validation_rows or args.max_steps)
    active = np.concatenate([train_rows, val_rows])

    # Standardise per-response features with TRAIN statistics only (A and B pooled -> symmetric).
    both = np.vstack([feats.FA[train_rows], feats.FB[train_rows]])
    mu, sd = both.mean(0), both.std(0) + 1e-6
    smu, ssd = feats.shared[train_rows].mean(0), feats.shared[train_rows].std(0) + 1e-6
    fa, fb, sh = (feats.FA - mu) / sd, (feats.FB - mu) / sd, (feats.shared - smu) / ssd
    if args.no_features:
        fa, fb, sh = np.zeros_like(fa), np.zeros_like(fb), np.zeros_like(sh)

    config = {"model": args.model, "revision": args.revision, "policy": POLICY,
              "architecture": "siamese shared encoder, mean pooling, order-equivariant head, hand-crafted features",
              "dataset_sha256": fingerprint,
              "split_files_sha256": {n: sha(args.splits / n) for n in ["manifest.json", "split_ids.csv"]},
              "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
              "accumulation": args.accumulation, "max_length_per_side": args.max_length,
              "prompt_cap": args.prompt_cap, "encoder_lr": args.encoder_lr, "head_lr": args.head_lr,
              "layer_decay": args.layer_decay, "weight_decay": args.weight_decay,
              "warmup_ratio": args.warmup_ratio, "schedule": "cosine", "features": not args.no_features,
              "train_rows": len(train_rows), "validation_rows": len(val_rows), "max_steps": args.max_steps,
              "pilot": pilot, "class_order": CLASS_NAMES, "device": device, "precision": "amp_fp16" if args.fp16 else "float32",
              "source_sha256": {p: sha(ROOT / p) for p in ["src/pairwise_deberta.py", "scripts/train_pairwise_deberta.py"]},
              "versions": {p: version(p) for p in ["torch", "transformers", "numpy", "pandas", "sentencepiece"]}}
    args.results.mkdir(parents=True, exist_ok=True)
    config_path, status_path = args.results / "run_config.json", args.results / "status.json"
    if args.resume:
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Resume configuration differs from original run")
    else:
        atomic_json(config_path, config)
    atomic_json(status_path, {"status": "preparing", "pilot": pilot})

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, cache_dir=str(args.model_cache), use_fast=True)
    tokens, token_path = tokenize_sides(df.iloc[active], tok, args.token_cache,
        {k: config[k] for k in ["model", "revision", "policy", "dataset_sha256"]} |
        {"max_length": args.max_length, "prompt_cap": args.prompt_cap})
    n = len(train_rows)
    labels = df.label.to_numpy()
    train_data = SiameseDataset(tokens, np.arange(n), fa[train_rows], fb[train_rows], sh[train_rows], labels[train_rows])
    val_data = SiameseDataset(tokens, np.arange(n, len(active)), fa[val_rows], fb[val_rows], sh[val_rows], labels[val_rows])

    encoder = AutoModel.from_pretrained(args.model, revision=args.revision, cache_dir=str(args.model_cache))
    model = SiamesePreferenceModel(encoder, fa.shape[1], sh.shape[1])
    model = full_precision_model(model, device)
    optimizer = torch.optim.AdamW(parameter_groups(model, args.encoder_lr, args.head_lr, args.layer_decay, args.weight_decay))
    per_epoch = math.ceil(math.ceil(n / args.batch_size) / args.accumulation)
    total = args.epochs * per_epoch
    if args.max_steps:
        total = min(total, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total * args.warmup_ratio), total)
    loss_fn = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    epoch_start, batch_start, updates = 0, 0, 0
    checkpoint = args.results / "checkpoints/last.pt"
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["configuration"] != config:
            raise ValueError("Checkpoint configuration differs")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epoch_start, batch_start, updates = state["epoch"], state["next_batch"], state["updates"]
        del state
    pad = tok.pad_token_id
    lengths = train_data.lengths()
    print(f"TRAINING siamese {args.model} on {device}; train={n:,} val={len(val_rows):,}; "
          f"{total:,} updates; effective batch {args.batch_size*args.accumulation} pairs; "
          f"{args.max_length} tokens/side", flush=True)

    t0, first, running = time.monotonic(), updates, []
    for epoch in range(epoch_start, args.epochs):
        if updates >= total:
            break
        order = length_grouped_order(lengths, args.batch_size, args.seed + epoch)
        batches = [order[i:i + args.batch_size] for i in range(0, n, args.batch_size)]
        model.train()
        for bi, idx in enumerate(batches):
            if epoch == epoch_start and bi < batch_start:
                continue
            b = {k: v.to(device) for k, v in collate([train_data[i] for i in idx], pad).items()}
            y = b.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
                logits = model(**b)
            loss = loss_fn(logits.float(), y)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss / args.accumulation).backward()
            running.append(float(loss.detach().cpu()))
            if (bi + 1) % args.accumulation and bi + 1 != len(batches):
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            updates += 1
            if device == "mps" and updates % 50 == 0:
                torch.mps.empty_cache()
            spu = (time.monotonic() - t0) / max(updates - first, 1)
            if updates % 25 == 0 or updates == first + 1 or pilot:
                avg = float(np.mean(running[-200:]))
                atomic_json(status_path, {"status": "training", "epoch": epoch + 1, "epochs": args.epochs,
                    "updates": updates, "total_updates": total, "recent_train_loss": avg,
                    "seconds_per_update": spu, "estimated_remaining_minutes": spu * (total - updates) / 60})
                print(f"epoch {epoch+1}/{args.epochs} update {updates}/{total} loss(avg200) {avg:.4f} "
                      f"{spu:.2f}s/upd, ~{spu*(total-updates)/60:.0f} min left", flush=True)
            if updates % args.checkpoint_every == 0 or updates == total or bi + 1 == len(batches):
                save_checkpoint(checkpoint, model, optimizer, scheduler, epoch, bi + 1, updates, config, device)
            if updates >= total:
                break
        batch_start = 0

    atomic_json(status_path, {"status": "evaluating", "updates": updates})
    ids, y = df.id.to_numpy()[val_rows], labels[val_rows]
    probs = predict(model, val_data, device, args.eval_batch_size, pad, fp16=args.fp16)
    probs_swapped = predict(model, val_data, device, args.eval_batch_size, pad, swap=True, fp16=args.fp16)
    validate_predictions(ids, probs, y, ids, y)
    variant = "siamese_len%d%s" % (args.max_length, "_nofeat" if args.no_features else "") + ("_pilot" if pilot else "")
    out = pred_path(args.results, "deberta", variant, args.seed)
    save_predictions(out, ids, probs, y)
    groups = df.prompt_group.to_numpy()[val_rows]
    metrics = summarize(y, probs)
    metrics["log_loss_ci95"] = bootstrap_log_loss_ci(y, probs, groups)
    calibrated, temps = crossfit_temperature(y, probs, groups)
    report = {**config, "status": "complete", "updates": updates,
              "parameters": sum(p.numel() for p in model.parameters()),
              "validation_metrics": metrics,
              "validation_metrics_crossfit_temperature": {**summarize(y, calibrated), "temperatures": temps},
              "order_check": {"max_abs_prob_diff_after_swap": float(np.abs(probs - probs_swapped).max()),
                              "top_label_agreement_after_swap": float((probs.argmax(1) == probs_swapped.argmax(1)).mean())},
              "predictions": str(out.relative_to(args.results)), "token_cache": token_path.name,
              "truncated_fields": (tokens["original"] > tokens["retained"]).sum(0).tolist(),
              "elapsed_seconds": time.monotonic() - started, "local_test_scored": False,
              "selection": "fixed_epoch_budget_no_validation_epoch_selection",
              "python": platform.python_version()}
    if not pilot:
        torch.save(model.state_dict(), args.results / "model.pt")
        tok.save_pretrained(args.results / "tokenizer")
        figures = args.results / "figures"; figures.mkdir(parents=True, exist_ok=True)
        reliability_figure(y, {"deberta_siamese": probs}, figures / "reliability.png")
    atomic_json(args.results / "metrics/validation.json", report)
    atomic_json(status_path, {"status": "complete", "updates": updates, "validation_metrics": metrics})
    print(json.dumps({k: report[k] for k in ["validation_metrics", "validation_metrics_crossfit_temperature", "order_check"]}, indent=1), flush=True)
    print("Done; local test not scored", flush=True)


if __name__ == "__main__":
    main()
