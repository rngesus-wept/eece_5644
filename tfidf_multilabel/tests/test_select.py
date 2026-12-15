import numpy as np
import pandas as pd
import pytest
from conftest import EMOTIONS, random_labels, sklearn_evaluate

from tfidf_multilabel.select import (best_constant, best_emotion_thresholds, best_per_model,
                                   best_shared_threshold, predict)


def scores(n, seed, ties=False):
    T, _ = random_labels(n, seed=seed)
    rng = np.random.default_rng(seed)
    S = T * 0.8 + rng.normal(0, 0.6, T.shape)
    return (np.round(S, 1) if ties else S), T


def brute_shared(S, Y):
    candidates = np.r_[np.unique(S), np.inf]
    return max(sklearn_evaluate(Y, predict(S, t))["jaccard"] for t in candidates)


@pytest.mark.parametrize("ties", [False, True])
def test_shared_threshold_is_the_best_cut(ties):
    S, Y = scores(120, 0, ties)
    t, jac = best_shared_threshold(S, Y)
    assert jac == pytest.approx(brute_shared(S, Y), abs=1e-12)
    assert sklearn_evaluate(Y, predict(S, t))["jaccard"] == pytest.approx(jac, abs=1e-12)


def test_shared_threshold_can_predict_nothing():
    Y = np.zeros((10, 11), int)
    t, jac = best_shared_threshold(np.random.default_rng(0).random((10, 11)), Y)
    assert t == np.inf and jac == 1.0


@pytest.mark.parametrize("ties", [False, True])
def test_emotion_thresholds_are_the_best_cuts(ties):
    S, Y = scores(150, 1, ties)
    t, f1 = best_emotion_thresholds(S, Y)
    P = predict(S, t)
    for j in range(S.shape[1]):
        def f(p, y=Y[:, j]):
            denom = 2 * (p & y).sum() + (p & ~y.astype(bool)).sum() + (~p.astype(bool) & y.astype(bool)).sum()
            return 0.0 if denom == 0 else 2 * (p & y).sum() / denom
        best = max(f((S[:, j] >= c).astype(int)) for c in np.r_[np.unique(S[:, j]), np.inf])
        assert f1[j] == pytest.approx(best, abs=1e-12)
        assert f(P[:, j]) == pytest.approx(f1[j], abs=1e-12)


def test_constant_is_the_best_label_set():
    _, Y = random_labels(80, seed=2)
    c, jac, names = best_constant(Y, EMOTIONS)
    assert jac == pytest.approx(sklearn_evaluate(Y, np.tile(c, (80, 1)))["jaccard"])
    rng = np.random.default_rng(0)
    for _ in range(200):
        other = rng.integers(0, 2, 11)
        assert sklearn_evaluate(Y, np.tile(other, (80, 1)))["jaccard"] <= jac + 1e-12
    assert names == ([e for e, on in zip(EMOTIONS, c) if on] or ["neutral"])


def test_best_per_model_takes_the_first_of_ties():
    table = pd.DataFrame({"model": ["a", "a", "a", "b"], "features": ["x", "y", "z", "x"],
                          "val_jaccard": [0.4, 0.5, 0.5, 0.3]})
    chosen = best_per_model(table)
    assert chosen["features"].tolist() == ["y", "x"]
