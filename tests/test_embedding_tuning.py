"""Guard train-only fold scaling and strict reuse of the original embedding cache."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.embedding_tuning import read_cached_documents, select_regularization
from src.embeddings import cached_documents


class TuningTests(unittest.TestCase):
    def test_cache_reuse_is_complete_ordered_and_read_only(self):
        class Encoder:
            dimension = 3

            def encode(self, texts):
                return (np.array([[len(t), 1, 2] for t in texts], dtype=np.float32),
                        np.array([len(t) for t in texts]), np.ones(len(texts), dtype=int))

        with tempfile.TemporaryDirectory() as directory:
            config = {"dimension": 3, "revision": "test"}
            vectors, _, _, filename = cached_documents(["a", "bb"], Encoder(), directory, config)
            before = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
            result, _, _, metadata = read_cached_documents(["bb", "a", "bb"], directory, config)
            np.testing.assert_array_equal(result, vectors[[1, 0, 1]])
            self.assertEqual(metadata["unique_cache_hits"], 2)
            self.assertEqual(metadata["new_texts_encoded"], 0)
            with self.assertRaises(ValueError):
                read_cached_documents(["not cached"], directory, config)
            self.assertEqual(before, hashlib.sha256(Path(filename).read_bytes()).hexdigest())
            with self.assertRaises(FileNotFoundError):
                read_cached_documents(["a"], directory, {**config, "revision": "other"})
            self.assertEqual(len(list(Path(directory).iterdir())), 1)

    def test_every_scaler_uses_only_its_fold_training_rows(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(90, 5))
        X[:, 0] = np.arange(90)
        y, groups = np.tile([0, 1, 2], 30), np.repeat(np.arange(30), 3)
        before = X.copy()
        fits = []
        original_fit = StandardScaler.fit

        def recording_fit(self, data, labels=None, **kwargs):
            fits.append(set(np.asarray(data)[:, 0].astype(int)))
            return original_fit(self, data, labels, **kwargs)

        with patch.object(StandardScaler, "fit", recording_fit):
            chosen, report = select_regularization(X, y, groups, [.01, 1.], n_folds=3)
        expected = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(X, y, groups))
        self.assertEqual(len(fits), 6)
        for candidate in range(2):
            for fold, (fit_i, eval_i) in enumerate(expected):
                self.assertEqual(fits[candidate*3+fold], set(fit_i))
                self.assertFalse(fits[candidate*3+fold] & set(eval_i))
                self.assertEqual(report["candidates"][candidate]["folds"][fold]["scaler_fit_rows"], len(fit_i))
                self.assertFalse(set(groups[fit_i]) & set(groups[eval_i]))
        self.assertEqual(chosen, min(report["candidates"], key=lambda r: r["mean_log_loss"])["C"])
        self.assertTrue(report["complete"])
        self.assertEqual(report["protocol"], "train_only_grouped_cv_3fold")
        np.testing.assert_array_equal(before, X)

    def test_invalid_search_inputs_fail_before_fitting(self):
        X = np.ones((9, 2))
        y, groups = np.tile([0, 1, 2], 3), np.repeat(np.arange(3), 3)
        for grid in [[], [0], [-1], [np.nan], [1, 1]]:
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                select_regularization(X, y, groups, grid)
        with self.assertRaises(ValueError):
            select_regularization(X, y, np.zeros(9), [1])


if __name__ == "__main__":
    unittest.main()
