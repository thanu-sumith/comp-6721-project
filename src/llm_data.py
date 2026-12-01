"""Tokenisation, truncation budgeting and A/B swapping for the LLM (LoRA/QLoRA) models.

Pure Python (no torch import) so it can be unit-tested without a GPU. Texts are tokenised
once; truncation to a given ``max_len`` is applied afterwards, so a truncation-length
ablation re-uses the same token ids.

Input layout:  "<prompt>: " P  "\n\n<response_a>: " A  "\n\n<response_b>: " B

Budget rules (all symmetric in A and B, so swapping A/B never changes how much text is kept):
  1. the prompt may use at most ``prompt_cap`` tokens;
  2. the remaining budget is shared by the two responses; a short response keeps all of its
     tokens and the other one gets the rest (water-filling);
  3. budget a short prompt/response leaves unused is handed back to a long prompt.

Label order everywhere: 0 = A wins, 1 = B wins, 2 = tie. Swapping A and B exchanges 0 and 1.
"""
from dataclasses import dataclass

import numpy as np

MARKERS = ("<prompt>: ", "\n\n<response_a>: ", "\n\n<response_b>: ")
SWAP_PERM = [1, 0, 2]


def swap_label(y):
    return SWAP_PERM[int(y)]


@dataclass
class Encoded:
    """Token ids (no special tokens) of every prompt / response A / response B."""
    prompt: list
    a: list
    b: list
    markers: tuple  # token ids of the three marker strings

    def __len__(self):
        return len(self.prompt)


def tokenize_texts(tokenizer, texts, max_chars, chunk=2000):
    """Token ids for each text, after cutting it to ``max_chars`` characters (speed only)."""
    out = []
    texts = list(texts)
    for i in range(0, len(texts), chunk):
        part = [t[:max_chars] for t in texts[i:i + chunk]]
        out.extend(tokenizer(part, add_special_tokens=False)["input_ids"])
    return out


def encode_split(tokenizer, prompts, resp_a, resp_b, max_len):
    """Tokenise one partition. ``max_chars`` is generous (6 chars/token) so truncation by
    token count, not by characters, is what actually decides what the model sees."""
    max_chars = 6 * max_len
    markers = tuple(tokenizer(m, add_special_tokens=False)["input_ids"] for m in MARKERS)
    return Encoded(
        prompt=tokenize_texts(tokenizer, prompts, max_chars),
        a=tokenize_texts(tokenizer, resp_a, max_chars),
        b=tokenize_texts(tokenizer, resp_b, max_chars),
        markers=markers)


def allocate(len_p, len_a, len_b, budget, prompt_cap):
    """How many tokens of prompt / A / B to keep within ``budget`` tokens in total."""
    p = min(len_p, prompt_cap, budget)
    rem = budget - p
    if len_a + len_b <= rem:
        a, b = len_a, len_b
    else:
        half = rem // 2
        if len_a <= half:
            a, b = len_a, rem - len_a
        elif len_b <= half:
            a, b = rem - len_b, len_b
        else:
            a = b = half
    p = min(len_p, budget - a - b)  # hand unused response budget back to a long prompt
    return p, a, b


def clip(ids, n, tail_frac=0.0):
    """Keep the first ``n`` tokens, or head + tail when ``tail_frac`` > 0."""
    if n <= 0:
        return []
    if len(ids) <= n:
        return list(ids)
    t = int(n * tail_frac)
    return list(ids[:n - t]) + (list(ids[-t:]) if t > 0 else [])


def build_input(enc, i, max_len, prompt_cap=256, tail_frac=0.0, swap=False):
    """Token ids for example ``i``; ``swap=True`` presents the responses in B, A order."""
    a, b = (enc.b[i], enc.a[i]) if swap else (enc.a[i], enc.b[i])
    m0, m1, m2 = enc.markers
    budget = max_len - len(m0) - len(m1) - len(m2)
    p_n, a_n, b_n = allocate(len(enc.prompt[i]), len(a), len(b), budget, prompt_cap)
    return (m0 + clip(enc.prompt[i], p_n, tail_frac) + m1 + clip(a, a_n, tail_frac)
            + m2 + clip(b, b_n, tail_frac))


def input_lengths(enc, max_len, prompt_cap=256, tail_frac=0.0):
    return np.array([len(build_input(enc, i, max_len, prompt_cap, tail_frac))
                     for i in range(len(enc))])


def truncation_stats(enc, max_len, prompt_cap=256):
    """Share of examples whose prompt / any response had to be cut at ``max_len``."""
    m_len = sum(len(m) for m in enc.markers)
    full = np.array([len(p) + len(a) + len(b) + m_len
                     for p, a, b in zip(enc.prompt, enc.a, enc.b)])
    kept = input_lengths(enc, max_len, prompt_cap)
    return {
        "max_len": int(max_len),
        "share_truncated": float((kept < full).mean()),
        "share_prompt_over_cap": float(np.mean([len(p) > prompt_cap for p in enc.prompt])),
        "mean_full_tokens": float(full.mean()),
        "p90_full_tokens": float(np.percentile(full, 90)),
        "mean_kept_tokens": float(kept.mean()),
    }


def subset_by_groups(groups, fraction, seed):
    """Positions of a random ``fraction`` of prompt groups (never splits a group)."""
    groups = np.asarray(groups)
    if fraction >= 1.0:
        return np.arange(len(groups))
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse)
    target, total, chosen = fraction * len(groups), 0, []
    for g in rng.permutation(len(uniq)):
        chosen.append(g)
        total += sizes[g]
        if total >= target:
            break
    return np.where(np.isin(inverse, chosen))[0]
