"""Helpers for scoring the Kaggle test.csv with a neural model and writing a submission."""
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import parse_turns

CLASS_COLS = ["winner_model_a", "winner_model_b", "winner_tie"]


def load_test_texts(path):
    """Return (ids, prompts, responses_a, responses_b) with the same turn-joining as load_data."""
    df = pd.read_csv(path)
    missing = [c for c in ["id", "prompt", "response_a", "response_b"] if c not in df.columns]
    if missing:
        raise SystemExit(f"test.csv is missing columns: {missing}")
    if df["id"].duplicated().any():
        raise SystemExit("test.csv has duplicate ids.")
    join = lambda col: df[col].map(lambda v: "\n".join(t or "" for t in parse_turns(v))).tolist()
    return df["id"].astype(str).tolist(), join("prompt"), join("response_a"), join("response_b")


def save_kaggle_probs(results, name, ids, probs):
    d = Path(results) / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}__kaggle_test.npz"
    np.savez_compressed(path, ids=np.asarray(ids).astype(str), probs=np.asarray(probs, dtype=np.float64))
    return path
