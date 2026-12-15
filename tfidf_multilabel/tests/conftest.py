import sys
import types
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score, jaccard_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tfidf_multilabel import data  # noqa: E402

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "love",
            "optimism", "pessimism", "sadness", "surprise", "trust"]
CUES = {e: [f"{e}{i}" for i in range(6)] for e in EMOTIONS}
FILLER = "the a of and to in on for with that said was".split()


def sklearn_evaluate(Y_true, Y_pred):
    """The same calls as semeval_data.evaluate()."""
    Y_true, Y_pred = np.asarray(Y_true, dtype=int), np.asarray(Y_pred, dtype=int)
    return {
        "jaccard": jaccard_score(Y_true, Y_pred, average="samples", zero_division=1.0),
        "micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
    }


def fake_team():
    return types.SimpleNamespace(EMOTIONS=EMOTIONS, evaluate=sklearn_evaluate)


def real_team():
    """The team's own semeval_data module, or a pytest skip if it is not here."""
    try:
        return data.import_team_module(data.default_team_repo())
    except (FileNotFoundError, ImportError) as err:
        pytest.skip(f"team semeval_data.py not available: {err}")


def make_split(n, seed, prefix):
    """Tweets carrying 0-3 emotions, each signalled by its own cue words, plus
    filler, a hashtag and sometimes an emoji. Every emotion occurs."""
    rng = np.random.default_rng(seed)
    Y = np.zeros((n, len(EMOTIONS)), dtype=int)
    text = []
    for i in range(n):
        k = rng.choice([0, 1, 2, 3], p=[0.1, 0.4, 0.35, 0.15])
        on = rng.choice(len(EMOTIONS), k, replace=False) if k else []
        if i < len(EMOTIONS):
            on = [i]
        Y[i, on] = 1
        words = [w for j in on for w in rng.choice(CUES[EMOTIONS[j]], 3)] + list(rng.choice(FILLER, 6))
        rng.shuffle(words)
        extra = " #mood" + (" \U0001F60A" if i % 3 == 0 else "")
        text.append(" ".join(words) + extra + f" n{prefix}{i}")
    return data.Split(np.array([f"{prefix}-{i}" for i in range(n)], dtype=object),
                      np.array(text, dtype=object), Y)


def make_splits(n_train=330, n_val=110, n_test=120):
    return {"train": make_split(n_train, 0, "tr"), "validation": make_split(n_val, 1, "va"),
            "test": make_split(n_test, 2, "te")}


def random_labels(n, k=11, seed=0, empty_share=0.15):
    """Random 0/1 matrices with plenty of all-zero rows on either side."""
    rng = np.random.default_rng(seed)
    T = (rng.random((n, k)) < 0.25).astype(int)
    P = (rng.random((n, k)) < 0.25).astype(int)
    T[rng.random(n) < empty_share] = 0
    P[rng.random(n) < empty_share] = 0
    T[:3], P[:3] = 0, 0          # gold empty and predicted empty
    T[3:5], P[5:7] = 0, 0        # one side empty
    P[:, -1] = 0                 # an emotion never predicted
    T[:, -2] = 0                 # an emotion never in gold
    return T, P


@pytest.fixture
def splits():
    return make_splits()
