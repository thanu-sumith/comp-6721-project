"""LoRA / QLoRA fine-tuning of a small decoder LLM with a 3-way classification head
(proposal section 4, "Parameter-efficient fine-tuning").

Same split, label order, swap augmentation + swap-averaged inference and output format as every
other model. Default base model: Qwen/Qwen2.5-1.5B (a 1-2B decoder). Use --qlora for 4-bit
quantisation (fits a free 16 GB T4); drop --qlora for plain LoRA on an A100/L4-class GPU.
Training uses a random subset of whole prompt GROUPS (--train-fraction) so a pilot is cheap
(the E3 learning curves say most signal arrives by 25-50% of the data).
The LAST epoch is reported (no best-epoch picking on validation). The local test partition is
scored only with --score-test, and the Kaggle test.csv only with --kaggle-test PATH.

Precision: bf16 is used automatically on GPUs that support it (A100/L4/H100); fp16 + GradScaler
on older GPUs (T4/P100). Qwen2.5 activations can overflow in fp16, so bf16 is preferred.

Kaggle/Colab setup
  !pip install -q transformers peft accelerate bitsandbytes sentencepiece
  !python scripts/finetune_lora.py --qlora --train-fraction 0.1 --max-len 512 --epochs 1   # pilot
  !python scripts/finetune_lora.py --qlora --train-fraction 0.25 --max-len 768 --epochs 1  # main
  # truncation-length ablation (proposal): repeat with --max-len 256 / 512 / 1024 --tag len256 ...
Outputs
  results/predictions/lora__<variant>__seed<k>__validation.npz    (variant = qlora | lora, + --tag)
  results/metrics/lora_<variant>_validation.json
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_split, pred_path, save_predictions, write_json  # noqa: E402
from src.kaggle_test import load_test_texts, save_kaggle_probs  # noqa: E402
from src.metrics import bootstrap_log_loss_ci, normalize, summarize  # noqa: E402
from src.models import SWAP_PERM, swap_labels  # noqa: E402


def encode(tok, prompts, a_list, b_list, max_len, swap=False):
    """Prompt gets 1/4 of the token budget, each response 3/8; a short template names each part."""
    bp = max_len // 4
    br = (max_len - bp - 24) // 2
    seg = lambda head, text, n: (tok(head, add_special_tokens=False)["input_ids"]
                                 + tok(text, add_special_tokens=False, truncation=True, max_length=n)["input_ids"])
    tail = tok("\n\nWhich response is better?", add_special_tokens=False)["input_ids"]
    out = []
    for p, a, b in zip(prompts, a_list, b_list):
        if swap:
            a, b = b, a
        out.append(seg("Prompt:\n", p, bp) + seg("\n\nResponse A:\n", a, br) + seg("\n\nResponse B:\n", b, br) + tail)
    return out


def batchify(ids, pad_id, device):
    import torch
    n = max(len(s) for s in ids)
    x = torch.full((len(ids), n), pad_id, dtype=torch.long)
    m = torch.zeros((len(ids), n), dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1   # right padding
    return x.to(device), m.to(device)


def predict(model, ids, pad_id, device, bs, amp_dtype):
    import torch
    model.eval()
    order = np.argsort([len(s) for s in ids])
    out = np.zeros((len(ids), 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            idx = order[i:i + bs]
            x, m = batchify([ids[j] for j in idx], pad_id, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=x, attention_mask=m).logits
            out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return out


def both_orders(model, tok_ids, tok_ids_sw, pad, device, bs, amp_dtype):
    p1 = predict(model, tok_ids, pad, device, bs, amp_dtype)
    p2 = predict(model, tok_ids_sw, pad, device, bs, amp_dtype)[:, SWAP_PERM]
    return normalize(0.5 * (p1 + p2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--qlora", action="store_true", help="4-bit quantised base model (QLoRA)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--train-fraction", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="suffix for the variant name, e.g. len256 for the truncation ablation")
    ap.add_argument("--score-test", action="store_true", help="also write local-test probabilities (final model, once)")
    ap.add_argument("--kaggle-test", default=None, help="path to Kaggle test.csv: write test probabilities")
    ap.add_argument("--dry-run", type=int, default=0, help="use only N train/validation rows (smoke test)")
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("--epochs must be at least 1")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    variant = ("qlora" if args.qlora else "lora") + (f"_{args.tag}" if args.tag else "")
    print("device:", device, "| base:", args.model, "| variant:", variant,
          "| precision:", "bf16" if use_bf16 else ("fp16" if device.type == "cuda" else "fp32"))

    df, fingerprint, split = load_split(args.data, args.splits)
    y = df.label.to_numpy()
    tr, va, te = ((split == s).to_numpy() for s in ["train", "validation", "test"])
    itr = np.where(tr)[0]
    if args.train_fraction < 1.0:                      # whole prompt groups, never split a prompt
        rng = np.random.default_rng(args.seed)
        groups = df.prompt_group.to_numpy()[itr]
        ug = np.unique(groups)
        keep = set(rng.choice(ug, int(len(ug) * args.train_fraction), replace=False))
        itr = itr[np.array([g in keep for g in groups])]
    iva = np.where(va)[0]
    if args.dry_run:
        itr, iva = itr[:args.dry_run], iva[:args.dry_run]
    print(f"training rows {len(itr):,} ({args.train_fraction:.0%} of train groups) | validation rows {len(iva):,}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    P, A, B = (df[c].tolist() for c in ["prompt_text", "response_a_text", "response_b_text"])
    sel = lambda L, idx: [L[i] for i in idx]
    t0 = time.time()
    enc = lambda idx, sw=False: encode(tok, sel(P, idx), sel(A, idx), sel(B, idx), args.max_len, sw)
    tr_ids, tr_sw = enc(itr), enc(itr, True)
    tr_all = tr_ids + tr_sw
    y_tr = np.concatenate([y[itr], swap_labels(y[itr])])
    va_ids, va_sw = enc(iva), enc(iva, True)
    print(f"tokenised in {time.time() - t0:.0f}s")

    kw = {}
    if args.qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=amp_dtype)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, torch_dtype=amp_dtype if device.type == "cuda" else torch.float32,
        device_map={"": 0} if device.type == "cuda" else None, **kw)
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = False
    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        task_type="SEQ_CLS", r=args.rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for _, prm in model.named_parameters():            # trainable params (LoRA + head) in fp32
        if prm.requires_grad:
            prm.data = prm.data.float()
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.0)
    n_batches = int(np.ceil(len(tr_all) / args.batch_size))
    steps = args.epochs * int(np.ceil(n_batches / args.grad_accum))   # includes the flushed partial step
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    # GradScaler only for fp16; bf16 has fp32's exponent range and needs no loss scaling
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not use_bf16)
    pad = tok.pad_token_id

    def optimizer_step():
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()

    opt.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        model.train()
        perm = np.random.default_rng(args.seed + epoch).permutation(len(tr_all))
        run, n_b = 0.0, 0
        for k in range(0, len(perm), args.batch_size):
            idx = perm[k:k + args.batch_size]
            x, m = batchify([tr_all[j] for j in idx], pad, device)
            lab = torch.tensor(y_tr[idx], device=device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=x, attention_mask=m).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), lab)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at epoch {epoch + 1} batch {n_b + 1}; "
                                   "try a lower --lr or a bf16-capable GPU")
            scaler.scale(loss / args.grad_accum).backward()
            n_b += 1; run += loss.item()
            if n_b % args.grad_accum == 0:
                optimizer_step()
            if n_b % (args.grad_accum * 10) == 0:
                print(f"  epoch {epoch + 1} batch {n_b}/{n_batches} "
                      f"train loss {run / (args.grad_accum * 10):.4f}  ({(time.time() - t0) / 60:.1f} min)")
                run = 0.0
        if n_b % args.grad_accum:                      # flush the leftover partial accumulation
            optimizer_step()
        p = both_orders(model, va_ids, va_sw, pad, device, args.batch_size * 4, amp_dtype)
        s = summarize(y[iva], p)
        print(f"epoch {epoch + 1}: validation log loss {s['log_loss']:.5f}  acc {s['accuracy']:.4f}")

    s["log_loss_ci95"] = bootstrap_log_loss_ci(y[iva], p, df.prompt_group.to_numpy()[iva])
    save_predictions(pred_path(Path(args.results), "lora", variant, args.seed), df.id.to_numpy()[iva], p, y[iva])
    write_json(Path(args.results) / "metrics" / f"lora_{variant}_validation.json", {
        "model": "lora", "variant": variant, "base_model": args.model, "qlora": args.qlora,
        "partition": "validation", "dataset_sha256": fingerprint, "train_fraction": args.train_fraction,
        "train_rows": int(len(itr)), "max_len": args.max_len, "epochs": args.epochs, "lr": args.lr,
        "lora_rank": args.rank, "effective_batch": args.batch_size * args.grad_accum, "seed": args.seed,
        "precision": "bf16" if use_bf16 else ("fp16" if device.type == "cuda" else "fp32"),
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dry_run": bool(args.dry_run), "validation_metrics": s})
    if args.score_test:
        ite = np.where(te)[0]
        pt = both_orders(model, enc(ite), enc(ite, True), pad, device, args.batch_size * 4, amp_dtype)
        save_predictions(pred_path(Path(args.results), "lora", variant, args.seed, "test"),
                         df.id.to_numpy()[ite], pt, y[ite])
        print("Wrote local-test probabilities. Score them ONCE with scripts/run_local_test.py --npz ...")
    if args.kaggle_test:
        tids, tp, ta, tb = load_test_texts(args.kaggle_test)
        k1 = encode(tok, tp, ta, tb, args.max_len); k2 = encode(tok, tp, ta, tb, args.max_len, True)
        pk = both_orders(model, k1, k2, pad, device, args.batch_size * 4, amp_dtype)
        print("Wrote", save_kaggle_probs(args.results, f"lora__{variant}", tids, pk),
              "-> python scripts/submission_from_probs.py <that file>")
    print("Done.")


if __name__ == "__main__":
    main()