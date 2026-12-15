import numpy as np
import pytest
from conftest import EMOTIONS, random_labels, real_team, sklearn_evaluate
from sklearn.metrics import precision_recall_fscore_support

from tfidf_multilabel.evaluate import (METRICS, bootstrap, holm, paired, per_emotion, pieces, point,
                                     resample_weights, swap_weights, swapped, weighted)


def cases():
    T, P = random_labels(300, seed=1)
    T2, P2 = T.copy(), P.copy()
    T2[:, 0] = P2[:, 0] = 0  # an emotion with no gold and no predictions
    return [(T, P), (T2, P2), (np.zeros((5, 11), int), np.zeros((5, 11), int)),
            (np.zeros((4, 11), int), np.eye(4, 11, dtype=int))]


def same(a, b):
    return all(a[m] == pytest.approx(b[m], abs=1e-12) for m in METRICS)


@pytest.mark.parametrize("case", range(4))
def test_point_matches_the_evaluate_calls(case):
    T, P = cases()[case]
    assert same(point(T, P), sklearn_evaluate(T, P))


def test_point_matches_the_team_evaluate_function():
    team = real_team()
    for T, P in cases():
        assert same(point(T, P), team.evaluate(T, P))


def test_empty_gold_and_empty_prediction_counts_as_one():
    T = np.zeros((2, 11), int)
    P = np.zeros((2, 11), int)
    P[1, 0] = 1
    assert pieces(T, P)[0].tolist() == [1.0, 0.0]
    assert point(T, P)["jaccard"] == 0.5 == sklearn_evaluate(T, P)["jaccard"]


@pytest.mark.parametrize("case", [0, 1])
def test_every_bootstrap_draw_equals_evaluate_on_that_resample(case):
    T, P = cases()[case]
    W = resample_weights(len(T), 25, seed=3)
    draws = weighted(W, pieces(T, P))
    for r in range(len(W)):
        rows = np.repeat(np.arange(len(T)), W[r].astype(int))
        assert same(dict(zip(METRICS, draws[r])), sklearn_evaluate(T[rows], P[rows]))
    ci = bootstrap(T, P, resample_weights(len(T), 400, seed=3))
    full = point(T, P)
    assert all(ci[m][0] <= full[m] <= ci[m][1] for m in METRICS)


def test_team_evaluate_on_resamples_too():
    team = real_team()
    T, P = cases()[1]
    W = resample_weights(len(T), 10, seed=4)
    draws = weighted(W, pieces(T, P))
    for r in range(len(W)):
        rows = np.repeat(np.arange(len(T)), W[r].astype(int))
        assert same(dict(zip(METRICS, draws[r])), team.evaluate(T[rows], P[rows]))


def test_paired_difference_and_swaps_equal_evaluate():
    T, A = random_labels(250, seed=5)
    _, B = random_labels(250, seed=6)
    W, S = resample_weights(len(T), 200, 0), swap_weights(len(T), 20, 1)
    result = {row["metric"]: row for row in paired(T, A, B, W, S)}
    ea, eb = sklearn_evaluate(T, A), sklearn_evaluate(T, B)
    for m in METRICS:
        assert result[m]["difference"] == pytest.approx(ea[m] - eb[m], abs=1e-12)
        assert result[m]["diff_low"] <= result[m]["difference"] <= result[m]["diff_high"]
        assert 0 < result[m]["p_value"] <= 1
    perm_a, perm_b = swapped(pieces(T, A), pieces(T, B), S)
    for r in range(len(S)):
        mask = S[r].astype(bool)[:, None]
        a2, b2 = np.where(mask, B, A), np.where(mask, A, B)
        assert same(dict(zip(METRICS, perm_a[r])), sklearn_evaluate(T, a2))
        assert same(dict(zip(METRICS, perm_b[r])), sklearn_evaluate(T, b2))


def test_identical_models_are_not_different():
    T, A = random_labels(100, seed=7)
    result = paired(T, A, A, resample_weights(100, 50), swap_weights(100, 50))
    assert all(r["difference"] == 0 and r["p_value"] == 1 for r in result)


def test_holm():
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_per_emotion_matches_sklearn():
    T, P = cases()[1]
    table = per_emotion(T, P, EMOTIONS)
    p, r, f, s = precision_recall_fscore_support(T, P, zero_division=0)
    assert table["precision"].tolist() == pytest.approx(p)
    assert table["recall"].tolist() == pytest.approx(r)
    assert table["f1"].tolist() == pytest.approx(f)
    assert table["support"].tolist() == s.tolist()
    assert table["f1"].mean() == pytest.approx(point(T, P)["macro_f1"])
