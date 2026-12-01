"""Balanced prompt/A/B packing and reusable datasets for full DeBERTa fine-tuning."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

MODEL_NAME = "microsoft/deberta-v3-xsmall"
MODEL_REVISION = "4b419818330868dff6a60ad3e6b1c730f8b8c0c6"
POLICY = "prompt_cap_balanced_answers_head_tail_v1"
CLASS_NAMES = ["A wins", "B wins", "tie"]


def full_precision_model(model, device):
    """HF can load this checkpoint in its stored float16 dtype; train in float32.

    Adam's epsilon can underflow with half-precision weights. Explicit conversion
    avoids relying on version-dependent from_pretrained dtype defaults.
    """
    model = model.to(device=device, dtype=torch.float32)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
        if parameter.is_floating_point() and parameter.dtype != torch.float32:
            raise ValueError("Full-precision training requires float32 parameters")
    return model


def head_tail(tokens, budget):
    if budget <= 0:
        return []
    if len(tokens) <= budget:
        return list(tokens)
    front = (budget + 1) // 2
    back = budget // 2
    return list(tokens[:front]) + (list(tokens[-back:]) if back else [])


def pack_tokens(prompt, a, b, cls_id, sep_id, pad_id, max_length=256, prompt_cap=64):
    """CLS prompt SEP A SEP B SEP; share answer budget and retain head+tail.

    Short answers donate unused budget to the other answer. The prompt budget is
    capped so a long prompt cannot consume the entire comparison input.
    """
    if max_length < 16 or not 0 <= prompt_cap <= max_length-6:
        raise ValueError("Invalid sequence length or prompt cap")
    p = head_tail(prompt, min(prompt_cap, len(prompt)))
    remaining = max_length - 4 - len(p)
    a_budget = min(len(a), (remaining + 1)//2)
    b_budget = min(len(b), remaining-a_budget)
    a_budget = min(len(a), remaining-b_budget)
    aa, bb = head_tail(a, a_budget), head_tail(b, b_budget)
    ids = [cls_id, *p, sep_id, *aa, sep_id, *bb, sep_id]
    mask = [1]*len(ids)
    ids += [pad_id]*(max_length-len(ids))
    mask += [0]*(max_length-len(mask))
    counts = {"original": [len(prompt), len(a), len(b)], "retained": [len(p), len(aa), len(bb)]}
    return ids, mask, counts


def tokenize_rows(df, tokenizer, cache_dir, configuration):
    """Encode only supplied train/validation rows; cache is fingerprinted by IDs and policy."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    identity = {**configuration, "ids_sha256": hashlib.sha256(
        json.dumps(df.id.astype(str).tolist()).encode()).hexdigest()}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"tokens_{signature}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            ids, mask, original, retained = [z[k] for k in ["input_ids", "attention_mask", "original", "retained"]]
        if ids.shape != (len(df), configuration["max_length"]) or mask.shape != ids.shape:
            raise ValueError("Token cache shape mismatch")
        print(f"Reused token cache for {len(df):,} rows", flush=True)
        return ids, mask, original, retained, path
    input_ids, masks, originals, retained = [], [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        texts = [row.prompt_text, row.response_a_text, row.response_b_text]
        tokens = [tokenizer.encode(t, add_special_tokens=False, truncation=False, verbose=False) for t in texts]
        ids, mask, counts = pack_tokens(*tokens, tokenizer.cls_token_id, tokenizer.sep_token_id,
            tokenizer.pad_token_id, configuration["max_length"], configuration["prompt_cap"])
        input_ids.append(ids); masks.append(mask)
        originals.append(counts["original"]); retained.append(counts["retained"])
        if (i+1) % 5000 == 0:
            print(f"Tokenized {i+1:,}/{len(df):,} rows", flush=True)
    arrays = [np.asarray(input_ids, dtype=np.int32), np.asarray(masks, dtype=np.uint8),
              np.asarray(originals, dtype=np.int32), np.asarray(retained, dtype=np.int32)]
    np.savez_compressed(path, input_ids=arrays[0], attention_mask=arrays[1], original=arrays[2], retained=arrays[3])
    return *arrays, path


class PairDataset(Dataset):
    def __init__(self, input_ids, attention_mask, labels):
        if len(input_ids) != len(labels) or np.shape(input_ids) != np.shape(attention_mask):
            raise ValueError("Token arrays and labels must be aligned")
        self.input_ids, self.attention_mask, self.labels = input_ids, attention_mask, np.asarray(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {"input_ids": torch.tensor(self.input_ids[index], dtype=torch.long),
                "attention_mask": torch.tensor(self.attention_mask[index], dtype=torch.long),
                "labels": torch.tensor(self.labels[index], dtype=torch.long)}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def save_checkpoint(path, model, optimizer, scheduler, epoch, next_batch, updates, configuration, device):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if device == "mps":
        torch.mps.synchronize()
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "epoch": epoch, "next_batch": next_batch,
             "updates": updates, "configuration": configuration, "torch_rng": torch.get_rng_state()}
    if device == "mps":
        state["mps_rng"] = torch.mps.get_rng_state()
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
