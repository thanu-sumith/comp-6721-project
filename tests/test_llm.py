"""Offline tests for the LLM pipeline: token budgeting, A/B swapping, and the train/predict
loop on a tiny RANDOM model (CPU, no downloads). Run: python tests/test_llm.py
The numbers mean nothing; this only checks the logic."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm_data import (Encoded, allocate, build_input, clip, encode_split,  # noqa: E402
                          subset_by_groups, swap_label, truncation_stats)


class FakeTokenizer:
    """One token per whitespace-separated word; ids are hashed word ids in [3, 100)."""
    pad_token_id = 0

    def __call__(self, texts, add_special_tokens=False):
        one = isinstance(texts, str)
        out = [[3 + (hash(w) % 97) for w in t.split()] for t in ([texts] if one else texts)]
        return {"input_ids": out[0] if one else out}


def test_allocate():
    assert allocate(5, 10, 10, 100, 256) == (5, 10, 10)           # all fits
    assert allocate(5, 10, 200, 100, 256) == (5, 10, 85)          # short A kept whole
    assert allocate(5, 300, 300, 105, 256) == (5, 50, 50)         # both long: even split
    p, a, b = allocate(500, 3, 3, 100, 64)                         # leftover goes to the prompt
    assert (a, b) == (3, 3) and p == 94
    for la, lb in [(10, 300), (120, 130), (400, 400), (0, 50)]:   # symmetric in A and B
        p1, a1, b1 = allocate(40, la, lb, 200, 64)
        p2, a2, b2 = allocate(40, lb, la, 200, 64)
        assert (p1, a1, b1) == (p2, b2, a2)
        assert p1 + a1 + b1 <= 200


def test_clip():
    ids = list(range(100))
    assert clip(ids, 10) == ids[:10]
    assert clip(ids, 10, 0.2) == ids[:8] + ids[-2:]
    assert clip(ids, 0) == [] and clip(ids, 500) == ids


def make_enc(n=6, seed=0):
    rng = np.random.default_rng(seed)
    words = lambda k: " ".join(f"w{j}" for j in rng.integers(0, 50, k))  # noqa: E731
    tok = FakeTokenizer()
    return encode_split(tok, [words(int(k)) for k in rng.integers(3, 400, n)],
                        [words(int(k)) for k in rng.integers(0, 600, n)],
                        [words(int(k)) for k in rng.integers(0, 600, n)], 512), tok


def test_build_input_and_swap():
    enc, _ = make_enc()
    for L in (64, 128, 512):
        for i in range(len(enc)):
            x = build_input(enc, i, L)
            assert len(x) <= L
            # swapping A/B == building the input from an encoding with A and B exchanged
            flipped = Encoded(enc.prompt, enc.b, enc.a, enc.markers)
            assert build_input(enc, i, L, swap=True) == build_input(flipped, i, L)
            # truncation keeps A and B symmetric: swapped input has the same length
            assert len(build_input(enc, i, L, swap=True)) == len(x)
    assert [swap_label(v) for v in (0, 1, 2)] == [1, 0, 2]
    s = truncation_stats(enc, 64)
    assert 0.0 <= s["share_truncated"] <= 1.0 and s["mean_kept_tokens"] <= 64


def test_subset_by_groups():
    groups = np.repeat(np.arange(100), 3)
    idx = subset_by_groups(groups, 0.25, 1)
    assert set(groups[idx]) and all((groups == g).sum() == (groups[idx] == g).sum()
                                    for g in set(groups[idx]))
    assert 70 <= len(idx) <= 90
    assert len(subset_by_groups(groups, 1.0, 1)) == 300


def test_train_predict_tiny_model():
    import torch
    from transformers import LlamaConfig, LlamaForSequenceClassification

    from src import lora

    torch.manual_seed(0)
    enc, tok = make_enc(n=24)
    cfg = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, num_labels=3,
                      max_position_embeddings=512, pad_token_id=0)
    model = LlamaForSequenceClassification(cfg)
    y = np.random.default_rng(1).integers(0, 3, len(enc))
    log = lora.train(model, enc, y, 0, 128, epochs=2, lr=1e-3, bs=4, accum=2, log_every=1)
    assert log and all(np.isfinite(r["train_loss"]) for r in log)
    p_ab = lora.predict(model, enc, 0, 128, bs=5)
    p_ba = lora.predict(model, enc, 0, 128, bs=5, swap=True)
    assert p_ab.shape == (len(enc), 3) and np.allclose(p_ab.sum(1), 1, atol=1e-5)
    assert np.isfinite(p_ba).all()
    # a zero-initialised head predicts exactly uniform probabilities (log loss = ln 3)
    fresh = LlamaForSequenceClassification(cfg)
    assert lora.zero_init_head(fresh) == 32 * 3
    p0 = lora.predict(fresh, enc, 0, 128, bs=5)
    assert np.allclose(p0, 1 / 3, atol=1e-6), p0[:2]
    # batch size must not change predictions (padding is masked correctly)
    p_ab2 = lora.predict(model, enc, 0, 128, bs=1)
    assert np.allclose(p_ab, p_ab2, atol=1e-4), np.abs(p_ab - p_ab2).max()


if __name__ == "__main__":
    for fn in (test_allocate, test_clip, test_build_input_and_swap, test_subset_by_groups,
               test_train_predict_tiny_model):
        fn()
        print("ok", fn.__name__)
    print("LLM TESTS PASSED (random tiny model; ignore any numbers)")
