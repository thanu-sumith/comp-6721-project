"""Fine-tune a pinned DeBERTa-v3-xsmall on the existing v1 train partition.

Fixed epoch budget; validation is evaluated only after training, not for epoch
selection. Full model weights are trained. Checkpoints permit mid-epoch resume.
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
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baseline import load_data, saved_split
from src.deberta import (CLASS_NAMES, MODEL_NAME, MODEL_REVISION, POLICY, PairDataset,
                         atomic_json, full_precision_model, save_checkpoint, tokenize_rows)
from src.embeddings import validate_predictions
from src.experiment import pred_path, save_predictions
from src.metrics import bootstrap_log_loss_ci, reliability_figure, summarize
from src.models import class_prior_probs


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/raw/train.csv")
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--model-cache", type=Path, default=ROOT / "data/cache/huggingface")
    ap.add_argument("--token-cache", type=Path, default=ROOT / "data/cache/deberta_tokens")
    ap.add_argument("--results", type=Path, default=ROOT / "results/deberta_v3_xsmall")
    ap.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accumulation", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--prompt-cap", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=.01)
    ap.add_argument("--warmup-ratio", type=float, default=.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-train-rows", type=int, default=0, help="Pilot only; 0 uses all train rows")
    ap.add_argument("--max-validation-rows", type=int, default=0, help="Pilot only; 0 uses full validation")
    ap.add_argument("--max-steps", type=int, default=0, help="Pilot only; 0 uses the fixed epoch budget")
    args = ap.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation, args.eval_batch_size, args.threads, args.checkpoint_every) < 1:
        ap.error("epochs, batch sizes, accumulation, threads and checkpoint interval must be positive")
    if not 16 <= args.max_length <= 512 or not 0 <= args.prompt_cap <= args.max_length-6:
        ap.error("Invalid input token budget")
    if args.learning_rate <= 0 or not 0 <= args.warmup_ratio < 1 or args.weight_decay < 0:
        ap.error("Invalid optimizer settings")
    if min(args.max_train_rows, args.max_validation_rows, args.max_steps) < 0:
        ap.error("Pilot limits cannot be negative")
    if args.results.exists() and any(args.results.iterdir()) and not args.resume:
        raise FileExistsError("Use --resume or a fresh --results directory to preserve prior runs")
    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Mac GPU unavailable in this process; run with GPU access or explicitly choose --device cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if device == "mps":
        torch.mps.manual_seed(args.seed)
    for name in ["manifest.json", "split_ids.csv"]:
        if not (args.splits/name).is_file():
            raise FileNotFoundError(f"Existing team split file required: {name}")
    started = time.monotonic()
    df, fingerprint = load_data(args.data)
    split = saved_split(df, fingerprint, args.splits)
    train = df.loc[split == "train"].copy()
    validation = df.loc[split == "validation"].copy()
    if args.max_train_rows:
        train = train.iloc[:args.max_train_rows]
    if args.max_validation_rows:
        validation = validation.iloc[:args.max_validation_rows]
    pilot = bool(args.max_train_rows or args.max_validation_rows or args.max_steps)
    active = __import__("pandas").concat([train, validation], ignore_index=True)
    config = {"model": MODEL_NAME, "revision": MODEL_REVISION, "policy": POLICY,
              "dataset_sha256": fingerprint,
              "split_files_sha256": {name: sha(args.splits/name) for name in ["manifest.json", "split_ids.csv"]},
              "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
              "accumulation": args.accumulation, "max_length": args.max_length,
              "prompt_cap": args.prompt_cap, "learning_rate": args.learning_rate,
              "weight_decay": args.weight_decay, "warmup_ratio": args.warmup_ratio,
              "train_rows": len(train), "validation_rows": len(validation),
              "max_steps": args.max_steps, "pilot": pilot, "class_order": CLASS_NAMES,
              "device": device, "threads": args.threads, "precision": "float32",
              "source_sha256": {p:sha(ROOT/p) for p in ["src/deberta.py", "scripts/train_deberta.py"]},
              "versions": {p:version(p) for p in ["torch", "transformers", "numpy", "pandas", "sentencepiece"]}}
    args.results.mkdir(parents=True, exist_ok=True)
    config_path = args.results / "run_config.json"
    if args.resume:
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Resume configuration differs from original run")
    else:
        atomic_json(config_path, config)
    status_path = args.results / "status.json"
    atomic_json(status_path, {"status": "preparing", "pilot": pilot, "train_rows": len(train), "validation_rows": len(validation)})
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
        cache_dir=str(args.model_cache), local_files_only=args.local_files_only,
        use_fast=True, trust_remote_code=False)
    input_ids, mask, original, retained, token_path = tokenize_rows(active, tokenizer,
        args.token_cache, {k: config[k] for k in ["model", "revision", "policy", "dataset_sha256", "split_files_sha256", "max_length", "prompt_cap"]})
    n = len(train)
    train_data = PairDataset(input_ids[:n], mask[:n], train.label.to_numpy())
    val_data = PairDataset(input_ids[n:], mask[n:], validation.label.to_numpy())
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME,
        revision=MODEL_REVISION, cache_dir=str(args.model_cache), local_files_only=args.local_files_only,
        trust_remote_code=False, num_labels=3, id2label=dict(enumerate(CLASS_NAMES)),
        label2id={name:i for i,name in enumerate(CLASS_NAMES)}, problem_type="single_label_classification")
    model = full_precision_model(model, device)
    backbone_name, backbone = next((name,p) for name,p in model.named_parameters()
        if name.startswith("deberta.encoder") and name.endswith("weight"))
    initial_backbone = backbone.detach().cpu().clone()
    initial_head = model.classifier.weight.detach().cpu().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    batches = math.ceil(n/args.batch_size)
    per_epoch = math.ceil(batches/args.accumulation)
    total_updates = args.epochs*per_epoch
    if args.max_steps:
        total_updates = min(total_updates, args.max_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer,
        num_warmup_steps=int(total_updates*args.warmup_ratio), num_training_steps=total_updates)
    epoch_start, batch_start, updates = 0, 0, 0
    checkpoint = args.results / "checkpoints/last.pt"
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["configuration"] != config:
            raise ValueError("Checkpoint configuration differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        epoch_start, batch_start, updates = state["epoch"], state["next_batch"], state["updates"]
        torch.set_rng_state(state["torch_rng"])
        if device == "mps" and "mps_rng" in state:
            torch.mps.set_rng_state(state["mps_rng"])
        del state
    print(f"TRAINING {MODEL_NAME} on {device}; train={n:,}; validation={len(validation):,}; pilot={pilot}", flush=True)
    print(f"Budget: {args.epochs} epochs; {total_updates:,} optimizer updates; effective batch {args.batch_size*args.accumulation}; max length {args.max_length}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    training_started = time.monotonic()
    first_update = updates
    last_loss = None
    for epoch in range(epoch_start, args.epochs):
        if updates >= total_updates:
            break
        generator = torch.Generator().manual_seed(args.seed+epoch)
        order = torch.randperm(n, generator=generator).tolist()
        loader = DataLoader(Subset(train_data, order), batch_size=args.batch_size,
                            shuffle=False, num_workers=0, generator=generator)
        model.train()
        for batch_index, batch in enumerate(loader):
            if epoch == epoch_start and batch_index < batch_start:
                continue
            batch = {key:value.to(device) for key,value in batch.items()}
            loss = model(**batch).loss
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite training loss; stopped before another update")
            group_start = (batch_index//args.accumulation)*args.accumulation*args.batch_size
            group_samples = min(args.accumulation*args.batch_size, n-group_start)
            (loss*(len(batch["labels"])/group_samples)).backward()
            last_loss = float(loss.detach().cpu())
            boundary = (batch_index+1) % args.accumulation == 0 or batch_index+1 == len(loader)
            if not boundary:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            updates += 1
            elapsed = time.monotonic()-training_started
            seconds_per_update = elapsed/max(updates-first_update, 1)
            progress = {"status": "training", "pilot": pilot, "epoch": epoch+1,
                "epochs": args.epochs, "updates": updates, "total_updates": total_updates,
                "last_microbatch_loss": last_loss, "seconds_per_update": seconds_per_update,
                "estimated_remaining_seconds": seconds_per_update*(total_updates-updates)}
            if updates == first_update+1 or updates % 10 == 0:
                atomic_json(status_path, progress)
                print(f"epoch {epoch+1}/{args.epochs}, update {updates}/{total_updates}, loss {last_loss:.4f}, {seconds_per_update:.2f}s/update", flush=True)
            if updates == 10 or updates % args.checkpoint_every == 0 or updates == total_updates or batch_index+1 == len(loader):
                save_checkpoint(checkpoint, model, optimizer, scheduler, epoch, batch_index+1,
                                updates, config, device)
                atomic_json(status_path, {**progress, "checkpoint": str(checkpoint.relative_to(args.results))})
                print(f"Checkpoint saved at update {updates}", flush=True)
            if updates >= total_updates:
                break
        batch_start = 0
    backbone_change = float(torch.linalg.vector_norm(backbone.detach().cpu()-initial_backbone))
    head_change = float(torch.linalg.vector_norm(model.classifier.weight.detach().cpu()-initial_head))
    if backbone_change <= 0 or head_change <= 0:
        raise AssertionError("Both encoder and classification head must update")
    atomic_json(status_path, {"status": "evaluating", "pilot": pilot, "updates": updates})
    model.eval(); probabilities = []
    with torch.inference_mode():
        for batch in DataLoader(val_data, batch_size=args.eval_batch_size, shuffle=False, num_workers=0):
            features = {key:value.to(device) for key,value in batch.items() if key != "labels"}
            probabilities.append(torch.softmax(model(**features).logits, dim=-1).float().cpu().numpy())
    probabilities = np.concatenate(probabilities)
    ids, labels = validation.id.to_numpy(), validation.label.to_numpy()
    validate_predictions(ids, probabilities, labels, ids, labels)
    variant = f"v3xsmall_len{args.max_length}" + ("_pilot" if pilot else "")
    output = pred_path(args.results, "deberta", variant, args.seed)
    save_predictions(output, ids, probabilities, labels)
    metrics = summarize(labels, probabilities)
    metrics["log_loss_ci95"] = bootstrap_log_loss_ci(labels, probabilities, validation.prompt_group.to_numpy())
    prior = summarize(labels, class_prior_probs(train.label.to_numpy(), len(labels)))
    model.save_pretrained(args.results / "model", safe_serialization=True)
    tokenizer.save_pretrained(args.results / "model")
    figures = args.results / "figures"; figures.mkdir(parents=True, exist_ok=True)
    reliability_figure(labels, {"deberta": probabilities}, figures / "reliability.png")
    report = {**config, "status": "complete", "device": device, "updates": updates,
        "parameters": sum(p.numel() for p in model.parameters()), "encoder_frozen": False,
        "encoder_weight_sample": backbone_name, "encoder_weight_change_l2": backbone_change,
        "classifier_weight_change_l2": head_change, "validation_metrics": metrics,
        "class_prior_metrics": prior, "predictions": str(output.relative_to(args.results)),
        "predictions_sha256": sha(output), "token_cache": token_path.name,
        "truncated_fields": (original>retained).sum(axis=0).tolist(),
        "original_tokens": original.sum(axis=0).tolist(), "retained_tokens": retained.sum(axis=0).tolist(),
        "elapsed_seconds": time.monotonic()-started, "local_test_scored": False,
        "selection": "fixed_epoch_budget_no_validation_epoch_selection",
        "versions": {p:version(p) for p in ["torch", "transformers", "numpy", "pandas", "sentencepiece"]},
        "python": platform.python_version(),
        "limitations": ["Existing v1 response-pair overlap remains documented.",
                        "Long inputs are truncated using a fixed balanced head/tail budget.",
                        "Single training seed; validation is a development result, not a final test score."]}
    for name,digest in config["split_files_sha256"].items():
        assert sha(args.splits/name) == digest
    atomic_json(args.results / "metrics/validation.json", report)
    atomic_json(status_path, {"status": "complete", "pilot": pilot, "updates": updates,
                             "validation_metrics": metrics, "elapsed_seconds": report["elapsed_seconds"]})
    print(json.dumps({"pilot":pilot,"validation":metrics,"encoder_weight_change_l2":backbone_change},indent=2),flush=True)
    print("Training and validation complete; final local test not scored", flush=True)


if __name__ == "__main__":
    main()
