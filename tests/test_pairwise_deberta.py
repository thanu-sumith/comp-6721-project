"""Contracts for the order-symmetric siamese DeBERTa model."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from transformers import DebertaV2Config, DebertaV2Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pairwise_deberta import (SiameseDataset, SiamesePreferenceModel, collate,
                                  length_grouped_order, pack_side, parameter_groups)


def tiny_model():
    torch.manual_seed(0)
    cfg = DebertaV2Config(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                          intermediate_size=32, max_position_embeddings=64)
    return SiamesePreferenceModel(DebertaV2Model(cfg), n_features=4, n_shared=2, feature_dim=8, hidden=16)


class PairwiseTests(unittest.TestCase):
    def test_pack_side_keeps_prompt_and_both_answer_ends(self):
        ids, (p, a) = pack_side(list(range(100, 200)), list(range(300, 400)), 1, 2, max_length=32, prompt_cap=8)
        self.assertEqual(len(ids), 32)
        self.assertEqual((p, a), (8, 21))
        self.assertEqual(ids[0], 1); self.assertEqual(ids.count(2), 2)
        for t in (100, 199, 300, 399):
            self.assertIn(t, ids)

    def test_short_answer_gives_room_to_long_prompt(self):
        ids, (p, a) = pack_side(list(range(100, 200)), [5, 6], 1, 2, max_length=32, prompt_cap=8)
        self.assertEqual((p, a), (27, 2))

    def test_swapping_answers_swaps_probabilities_exactly(self):
        model = tiny_model().eval()
        a, b = np.array([1, 5, 6, 2, 7, 8, 9, 2]), np.array([1, 5, 6, 2, 10, 2])
        fa, fb, sh = np.random.rand(4), np.random.rand(4), np.random.rand(2)
        tokens = {"a_ids": np.concatenate([a, b]), "a_off": np.array([0, 8, 14]),
                  "b_ids": np.concatenate([b, a]), "b_off": np.array([0, 6, 14])}
        data = SiameseDataset(tokens, [0, 1], [fa, fb], [fb, fa], [sh, sh], [0, 1])
        with torch.no_grad():
            batch = collate([data[0], data[1]], pad_id=0)
            batch.pop("labels")
            p = torch.softmax(model(**batch), -1).numpy()
        np.testing.assert_allclose(p[0], p[1][[1, 0, 2]], atol=1e-5)

    def test_length_grouped_order_is_a_permutation(self):
        lengths = np.random.default_rng(0).integers(5, 500, 103)
        order = length_grouped_order(lengths, 8, seed=1, bucket_batches=3)
        self.assertEqual(sorted(order), list(range(103)))

    def test_layerwise_rates_and_head_rate(self):
        model = tiny_model()
        groups = parameter_groups(model, 1e-4, 1e-3, 0.5, 0.01)
        rates = sorted({g["lr"] for g in groups})
        self.assertEqual(rates[-1], 1e-3)
        self.assertIn(1e-4 * 0.5 ** 2, rates)  # embeddings at the bottom
        self.assertEqual(sum(len(g["params"]) for g in groups), len(list(model.parameters())))


if __name__ == "__main__":
    unittest.main()
