"""Input balance, label alignment and safe resumable checkpoint contracts."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.deberta import PairDataset, full_precision_model, head_tail, pack_tokens, save_checkpoint


class DebertaTests(unittest.TestCase):
    def test_half_precision_checkpoint_is_converted_before_optimizer_steps(self):
        model = full_precision_model(torch.nn.Linear(3, 3).half(), "cpu")
        self.assertTrue(all(p.dtype == torch.float32 and p.requires_grad for p in model.parameters()))
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        for _ in range(2):
            model(torch.ones((2, 3))).square().mean().backward()
            optimizer.step(); optimizer.zero_grad()
        self.assertTrue(all(torch.isfinite(p).all().item() for p in model.parameters()))

    def test_balanced_long_inputs_keep_both_answer_boundaries(self):
        prompt = list(range(100, 200))
        a, b = list(range(300, 400)), list(range(500, 600))
        ids, mask, counts = pack_tokens(prompt, a, b, 1, 2, 0, max_length=32, prompt_cap=8)
        self.assertEqual(len(ids), 32)
        self.assertEqual(len(mask), 32)
        self.assertEqual(counts["retained"], [8, 10, 10])
        self.assertEqual(ids.count(2), 3)
        for token in [prompt[0], prompt[-1], a[0], a[-1], b[0], b[-1]]:
            self.assertIn(token, ids)
        self.assertEqual(sum(mask), 32)

    def test_short_answer_donates_space_and_empty_answers_stay_valid(self):
        a, b = [300, 301], list(range(500, 600))
        ids, mask, counts = pack_tokens([100]*5, a, b, 1, 2, 0, max_length=32, prompt_cap=8)
        self.assertEqual(counts["retained"], [5, 2, 21])
        empty, empty_mask, stats = pack_tokens([], [], [], 1, 2, 0, max_length=16, prompt_cap=8)
        self.assertEqual(empty[:4], [1, 2, 2, 2])
        self.assertEqual(sum(empty_mask), 4)
        self.assertEqual(stats["retained"], [0, 0, 0])
        self.assertEqual(head_tail([10, 11, 12], 1), [10])

    def test_dataset_keeps_label_alignment(self):
        ds = PairDataset(np.array([[1, 4, 2], [1, 5, 2]]), np.ones((2, 3)), [2, 0])
        self.assertEqual(ds[0]["labels"].item(), 2)
        self.assertEqual(ds[1]["input_ids"].tolist(), [1, 5, 2])
        self.assertEqual(ds[1]["labels"].dtype, torch.long)
        with self.assertRaises(ValueError):
            PairDataset(np.ones((2, 3)), np.ones((2, 3)), [0])

    def test_checkpoint_can_be_reloaded_with_optimizer_and_rng(self):
        model = torch.nn.Linear(3, 3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
        model(torch.ones((2, 3))).sum().backward()
        optimizer.step(); scheduler.step(); optimizer.zero_grad()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"last.pt"
            save_checkpoint(path, model, optimizer, scheduler, 0, 4, 1, {"seed": 42}, "cpu")
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(state["next_batch"], 4)
            self.assertEqual(state["updates"], 1)
            replica = torch.nn.Linear(3, 3)
            replica.load_state_dict(state["model"])
            torch.testing.assert_close(replica.weight, model.weight)
            self.assertIn("torch_rng", state)
            self.assertFalse(path.with_suffix(".tmp").exists())


if __name__ == "__main__":
    unittest.main()
