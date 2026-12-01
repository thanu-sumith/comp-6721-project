"""LoRA / QLoRA fine-tuning of a small decoder LLM with a 3-way classification head.

``train`` and ``predict`` work on any Hugging Face ``*ForSequenceClassification`` model
(they are tested on a tiny random model on CPU); ``build_model`` adds the PEFT adapters.
Only the TRAIN partition is used for fitting; scoring is on VALIDATION (the local test
partition is never touched here).
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .llm_data import SWAP_PERM, build_input, swap_label

# ---------------------------------------------------------------------------- model


def pick_dtype(name="auto"):
    if name == "fp32" or not torch.cuda.is_available():
        return torch.float32
    if name == "bf16" or (name == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16  # e.g. Kaggle T4 / P100


def build_model(model_name, tokenizer, dtype, load_4bit=False, lora_r=16, lora_alpha=32,
                lora_dropout=0.05, target_modules="all-linear", grad_ckpt=True):
    """Base model + LoRA adapters. The classification head is trained in full (fp32)."""
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

    kwargs = {"num_labels": 3, "torch_dtype": dtype, "low_cpu_mem_usage": True}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    if load_4bit or torch.cuda.is_available():
        # Load weights straight onto the GPU: avoids building the whole model in host RAM
        # first (that allocation crashed the process on an 8 GB Windows laptop).
        kwargs["device_map"] = {"": 0}
    model = AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if load_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
    elif grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=lora_alpha,
                     lora_dropout=lora_dropout, target_modules=target_modules)
    model = get_peft_model(model, cfg)
    for p in model.parameters():  # fp16 weights cannot be trained stably; adapters + head in fp32
        if p.requires_grad:
            p.data = p.data.float()
    zero_init_head(model)
    return model


def zero_init_head(model):
    """Zero the trainable classification head so training starts from uniform predictions
    (log loss = ln 3). A randomly initialised head on a decoder LLM's large final-layer
    activations gives confidently wrong logits (smoke run: training loss ~2.9, above ln 3)."""
    n = 0
    for name, p in model.named_parameters():
        if p.requires_grad and "score" in name:
            p.data.zero_()
            n += p.numel()
    return n


def trainable_summary(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": int(trainable), "total_params": int(total)}


# ---------------------------------------------------------------------------- batching


def collate(seqs, pad_id, device):
    """Right-pad to the longest sequence in the batch."""
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids.to(device), mask.to(device)


def _forward(model, seqs, pad_id, device, amp_dtype):
    ids, mask = collate(seqs, pad_id, device)
    with torch.autocast(device_type=device.type, dtype=amp_dtype,
                        enabled=amp_dtype != torch.float32 and device.type == "cuda"):
        logits = model(input_ids=ids, attention_mask=mask).logits
    return logits.float()


def _length_grouped_batches(lengths, bs, rng, mega=32):
    """Shuffle, sort inside chunks of ``mega`` batches by length (less padding), shuffle batches."""
    order = rng.permutation(len(lengths))
    batches = []
    for s in range(0, len(order), bs * mega):
        chunk = order[s:s + bs * mega]
        chunk = chunk[np.argsort(lengths[chunk])]
        batches += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    return [batches[i] for i in rng.permutation(len(batches))]


# ---------------------------------------------------------------------------- train / predict


def train(model, enc, y, pad_id, max_len, prompt_cap=256, tail_frac=0.0, epochs=1, lr=1e-4,
          bs=4, accum=8, warmup=0.05, weight_decay=0.01, swap_aug=True, seed=42,
          amp_dtype=torch.float32, log_every=25, max_steps=None):
    """Fine-tune on ``enc`` / ``y``. With ``swap_aug`` each example is shown in a random A/B
    order every epoch (labels 0/1 swapped accordingly). Returns a list of log dicts."""
    device = next(model.parameters()).device
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    n_batches = math.ceil(len(y) / bs)
    total = max(1, math.ceil(n_batches / accum) * epochs)
    if max_steps:
        total = min(total, max_steps)
    warm = max(1, int(warmup * total))

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16 and device.type == "cuda")
    lengths = np.array([len(build_input(enc, i, max_len, prompt_cap, tail_frac))
                        for i in range(len(y))])
    model.train()
    logs, step, micro, run_loss, run_n, t0 = [], 0, 0, 0.0, 0, time.time()
    for epoch in range(epochs):
        for batch in _length_grouped_batches(lengths, bs, rng):
            swaps = rng.random(len(batch)) < 0.5 if swap_aug else np.zeros(len(batch), bool)
            seqs = [build_input(enc, int(i), max_len, prompt_cap, tail_frac, swap=bool(s))
                    for i, s in zip(batch, swaps)]
            labels = torch.tensor([swap_label(y[i]) if s else int(y[i])
                                   for i, s in zip(batch, swaps)], device=device)
            logits = _forward(model, seqs, pad_id, device, amp_dtype)
            loss = F.cross_entropy(logits, labels)
            scaler.scale(loss / accum).backward()
            run_loss += float(loss) * len(batch)
            run_n += len(batch)
            micro += 1
            if micro % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % log_every == 0 or step == total:
                    logs.append({"step": step, "epoch": epoch, "train_loss": run_loss / run_n,
                                 "lr": sched.get_last_lr()[0], "seconds": time.time() - t0})
                    print(f"  step {step}/{total}  loss {logs[-1]['train_loss']:.4f}  "
                          f"{logs[-1]['seconds'] / 60:.1f} min", flush=True)
                    run_loss, run_n = 0.0, 0
                if max_steps and step >= max_steps:
                    return logs
    return logs


@torch.no_grad()
def predict(model, enc, pad_id, max_len, prompt_cap=256, tail_frac=0.0, bs=8, swap=False,
            amp_dtype=torch.float32):
    """Class probabilities in the ORIGINAL class order. With ``swap=True`` the responses are
    shown as (B, A) and the outputs are permuted back, so rows are directly comparable."""
    device = next(model.parameters()).device
    model.eval()
    seqs = [build_input(enc, i, max_len, prompt_cap, tail_frac, swap=swap) for i in range(len(enc))]
    order = np.argsort([len(s) for s in seqs])
    probs = np.zeros((len(seqs), 3), dtype=np.float64)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        logits = _forward(model, [seqs[i] for i in idx], pad_id, device, amp_dtype)
        p = torch.softmax(logits, dim=-1).cpu().numpy()
        probs[idx] = p[:, SWAP_PERM] if swap else p
    return probs
