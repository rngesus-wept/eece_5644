"""Shared data access + scoring for every model in the project.

Import this from any experiment so all models use the same splits, the same
label order and the same metrics:

    from semeval_data import EMOTIONS, load_splits, evaluate

Run `python prepare_data.py` once first to create the .arrow files.
"""

import os

import numpy as np
from datasets import load_from_disk
from sklearn.metrics import f1_score, jaccard_score

EMOTIONS = [
    "anger", "anticipation", "disgust", "fear", "joy", "love",
    "optimism", "pessimism", "sadness", "surprise", "trust",
]

# Override with the SEMEVAL_DATA_DIR environment variable (e.g. on Colab).
DATA_DIR = os.environ.get(
    "SEMEVAL_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "semeval2018_task1", "subtask5.english"),
)


def load_dataset_dict(data_dir=DATA_DIR):
    """Hugging Face DatasetDict with train / validation / test (for transformers)."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"{data_dir} not found. Run `python prepare_data.py` first.")
    return load_from_disk(data_dir)


def load_splits(data_dir=DATA_DIR):
    """{split: (texts, Y)} with texts a list of str and Y an (n, 11) int 0/1 array.

    Column j of Y is EMOTIONS[j]. An all-zero row is a neutral tweet.
    """
    ds = load_dataset_dict(data_dir)
    out = {}
    for name in ("train", "validation", "test"):
        df = ds[name].to_pandas()
        out[name] = (df["Tweet"].tolist(), df[EMOTIONS].astype(int).to_numpy())
    return out


def evaluate(Y_true, Y_pred):
    """SemEval-2018 E-c metrics. Jaccard is the official primary metric."""
    Y_true, Y_pred = np.asarray(Y_true, dtype=int), np.asarray(Y_pred, dtype=int)
    return {
        # Per tweet |gold ∩ pred| / |gold ∪ pred|, averaged. Neutral predicted
        # as neutral counts as 1.0.
        "jaccard": jaccard_score(Y_true, Y_pred, average="samples", zero_division=1.0),
        "micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
    }


def labels_to_names(row):
    """[0,1,0,...] -> ['anticipation', ...]; all zeros -> ['neutral']."""
    return [e for e, on in zip(EMOTIONS, row) if on] or ["neutral"]


def names_to_labels(names):
    """['joy', 'love'] -> [0,0,0,0,1,1,0,0,0,0,0]. Unknown names are ignored."""
    names = {n.strip().lower() for n in names}
    return [int(e in names) for e in EMOTIONS]
