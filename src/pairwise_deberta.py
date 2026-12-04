"""Order-symmetric ("siamese") DeBERTa preference model.

Each answer is encoded *together with the prompt* by one shared encoder:

    side_A = [CLS] prompt [SEP] answer A [SEP]
    side_B = [CLS] prompt [SEP] answer B [SEP]

so attention can relate every answer token to the request it is answering. The
two pooled vectors are compared by a head that is exactly order-equivariant:

    logit(A wins) = score(u_A, u_B)        logit(B wins) = score(u_B, u_A)
    logit(tie)    = tie(u_A + u_B, |u_A - u_B|, u_A * u_B)

Swapping A and B therefore swaps the first two probabilities exactly; the model
cannot learn a "first answer wins" shortcut, which the earlier cross-encoder did.
Standardised hand-crafted response features (length, lists, refusals, prompt
overlap, ...) are concatenated to each side so the encoder only needs to learn
what those surface cues miss.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .deberta import head_tail

POLICY = "siamese_prompt_answer_head_tail_v1"


def pack_side(prompt, answer, cls_id, sep_id, max_length=512, prompt_cap=96):
    """[CLS] prompt [SEP] answer [SEP], unpadded. Head+tail kept when truncated.

    An answer shorter than its budget donates the rest to the prompt (up to the
    prompt's own length), and vice versa.
    """
    if max_length < 16 or not 0 <= prompt_cap <= max_length - 3:
        raise ValueError("Invalid sequence length or prompt cap")
    room = max_length - 3
    p_budget = min(len(prompt), prompt_cap)
    a_budget = min(len(answer), room - p_budget)
    p_budget = min(len(prompt), room - a_budget)
    p, a = head_tail(prompt, p_budget), head_tail(answer, a_budget)
    return [cls_id, *p, sep_id, *a, sep_id], (len(p), len(a))


def tokenize_sides(df, tokenizer, cache_dir, configuration):
    """Tokenize A and B sides for every row; ragged arrays cached as flat+offsets."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    identity = {**configuration, "ids_sha256": hashlib.sha256(
        json.dumps(df.id.astype(str).tolist()).encode()).hexdigest()}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"siamese_{signature}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        print(f"Reused token cache for {len(df):,} rows", flush=True)
        return {k: z[k] for k in z.files}, path
    flat, offsets, original, retained = {"a": [], "b": []}, {"a": [0], "b": [0]}, [], []
    enc = lambda t: tokenizer.encode(t, add_special_tokens=False, truncation=False, verbose=False)
    for i, row in enumerate(df.itertuples(index=False)):
        p, a, b = enc(row.prompt_text), enc(row.response_a_text), enc(row.response_b_text)
        kept = []
        for side, answer in (("a", a), ("b", b)):
            ids, counts = pack_side(p, answer, tokenizer.cls_token_id, tokenizer.sep_token_id,
                                    configuration["max_length"], configuration["prompt_cap"])
            flat[side].extend(ids)
            offsets[side].append(len(flat[side]))
            kept.append(counts)
        original.append([len(p), len(a), len(b)])
        retained.append([min(kept[0][0], kept[1][0]), kept[0][1], kept[1][1]])
        if (i + 1) % 10000 == 0:
            print(f"Tokenized {i+1:,}/{len(df):,} rows", flush=True)
    arrays = {"a_ids": np.asarray(flat["a"], np.int32), "a_off": np.asarray(offsets["a"], np.int64),
              "b_ids": np.asarray(flat["b"], np.int32), "b_off": np.asarray(offsets["b"], np.int64),
              "original": np.asarray(original, np.int32), "retained": np.asarray(retained, np.int32)}
    np.savez_compressed(path, **arrays)
    return arrays, path


class SiameseDataset(Dataset):
    """Row i -> (side A tokens, side B tokens, A features, B features, shared, label)."""

    def __init__(self, tokens, rows, fa, fb, shared, labels):
        if not len(rows) == len(fa) == len(fb) == len(shared) == len(labels):
            raise ValueError("Rows, features and labels must be aligned")
        self.t, self.rows = tokens, np.asarray(rows)
        self.fa, self.fb, self.shared = (np.asarray(x, np.float32) for x in (fa, fb, shared))
        self.labels = np.asarray(labels)

    def __len__(self):
        return len(self.labels)

    def side(self, key, row):
        o = self.t[f"{key}_off"]
        return self.t[f"{key}_ids"][o[row]:o[row + 1]]

    def lengths(self):
        la = np.diff(self.t["a_off"])[self.rows]
        lb = np.diff(self.t["b_off"])[self.rows]
        return np.maximum(la, lb)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.side("a", r), self.side("b", r), self.fa[i], self.fb[i], self.shared[i], self.labels[i]


def collate(batch, pad_id, multiple=64):
    """Pad A and B sides to one common length so they run in a single encoder call.

    The width is rounded up to a multiple of `multiple` so the Mac GPU sees only a
    handful of distinct shapes (each new shape costs kernel compilation + cache memory).
    """
    a, b, fa, fb, sh, y = zip(*batch)
    seqs = list(a) + list(b)
    width = max(len(s) for s in seqs)
    width = -(-width // multiple) * multiple
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.as_tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return {"input_ids": ids, "attention_mask": mask,
            "fa": torch.as_tensor(np.stack(fa)), "fb": torch.as_tensor(np.stack(fb)),
            "shared": torch.as_tensor(np.stack(sh)), "labels": torch.as_tensor(np.asarray(y), dtype=torch.long)}


def length_grouped_order(lengths, batch_size, seed, bucket_batches=50):
    """Shuffle, then sort inside large buckets so batches have similar lengths
    (less padding, much faster on long inputs) while batch order stays random."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    bucket = batch_size * bucket_batches
    batches = []
    for start in range(0, len(order), bucket):
        chunk = order[start:start + bucket]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return [int(i) for batch in batches for i in batch]


class SymmetricHead(nn.Module):
    def __init__(self, dim, hidden=256, dropout=0.1):
        super().__init__()
        self.score = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * dim, hidden), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.tie = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, ua, ub):
        sa = self.score(torch.cat([ua, ub, ua - ub, ua * ub], -1))
        sb = self.score(torch.cat([ub, ua, ub - ua, ua * ub], -1))
        tie = self.tie(torch.cat([ua + ub, (ua - ub).abs(), ua * ub], -1))
        return torch.cat([sa, sb, tie], -1)


class SiamesePreferenceModel(nn.Module):
    def __init__(self, encoder, n_features, n_shared, feature_dim=64, hidden=256, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.features = nn.Sequential(nn.Linear(n_features + n_shared, feature_dim), nn.GELU())
        self.head = SymmetricHead(h + feature_dim, hidden, dropout)

    @staticmethod
    def mean_pool(hidden, mask):
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1).clamp_min(1.0)

    def forward(self, input_ids, attention_mask, fa, fb, shared):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = self.mean_pool(out, attention_mask)
        n = fa.shape[0]
        ha, hb = pooled[:n], pooled[n:]
        ua = torch.cat([ha, self.features(torch.cat([fa, shared], -1))], -1)
        ub = torch.cat([hb, self.features(torch.cat([fb, shared], -1))], -1)
        return self.head(ua, ub)


def parameter_groups(model, encoder_lr, head_lr, layer_decay, weight_decay):
    """Layer-wise LR decay: top encoder layers move most, embeddings least; fresh head fastest."""
    layers = model.encoder.config.num_hidden_layers
    groups = {}
    for name, p in model.named_parameters():
        if not name.startswith("encoder."):
            depth, lr = None, head_lr
        elif ".layer." in name:
            depth = int(name.split(".layer.")[1].split(".")[0]) + 1
            lr = encoder_lr * layer_decay ** (layers - depth)
        elif "embeddings" in name:
            depth, lr = 0, encoder_lr * layer_decay ** layers
        else:
            depth, lr = layers, encoder_lr
        wd = 0.0 if p.ndim == 1 or "LayerNorm" in name or "bias" in name else weight_decay
        groups.setdefault((lr, wd), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]
