import numpy as np
import pytest
from conftest import EMOTIONS, make_splits
from sklearn.base import clone
from sklearn.naive_bayes import MultinomialNB

from tfidf_multilabel.evaluate import top_terms
from tfidf_multilabel.features import feature_sets
from tfidf_multilabel.models import (BIG, ALPHAS, CS, EmotionCentroids, OneVsRest, at_grid_edge, converged,
                                   logistic, model_grid, nb_pair, term_scores)


@pytest.fixture
def fitted():
    splits = make_splits()
    vec = clone(feature_sets()["tfidf-1gram"])
    X = vec.fit_transform(splits["train"].text)
    return splits, vec, X


def test_every_model_scores_every_emotion(fitted):
    splits, vec, X = fitted
    X_val = vec.transform(splits["validation"].text)
    for name, options in model_grid().items():
        params, factory = options[0]
        model = factory().fit(X, splits["train"].Y)
        S = model.scores(X_val)
        assert S.shape == (X_val.shape[0], len(EMOTIONS)) and np.isfinite(S).all(), name
        assert term_scores(model, X.shape[1]).shape == (len(EMOTIONS), X.shape[1])


def test_one_class_emotions_get_constant_scores(fitted):
    splits, _, X = fitted
    Y = splits["train"].Y.copy()
    Y[:, 0], Y[:, 1] = 0, 1
    S = OneVsRest(MultinomialNB()).fit(X, Y).scores(X)
    assert (S[:, 0] == -BIG).all() and (S[:, 1] == BIG).all()
    S = logistic(1.0).fit(X, Y).scores(X)
    assert (S[:, 0] == -BIG).all()


def test_multinomial_and_complement_nb_differ_by_a_constant_per_emotion(fitted):
    splits, vec, X = fitted
    X_val = vec.transform(splits["validation"].text)
    for alpha in (0.01, 1.0):
        mnb, cnb = (m.fit(X, splits["train"].Y) for m in nb_pair(alpha))
        offset = cnb.scores(X_val) - mnb.scores(X_val)
        assert np.ptp(offset, axis=0).max() < 1e-8
        prior = np.log(splits["train"].Y.mean(0)) - np.log1p(-splits["train"].Y.mean(0))
        assert offset[0] == pytest.approx(-prior)


def test_centroid_scores_are_cosines(fitted):
    splits, _, X = fitted
    model = EmotionCentroids().fit(X, splits["train"].Y)
    S = model.scores(X)
    assert S.min() >= 0 and S.max() <= 1 + 1e-12


def test_top_terms_find_the_cue_words(fitted):
    splits, vec, X = fitted
    model = logistic(10.0).fit(X, splits["train"].Y)
    terms = top_terms(model, vec.get_feature_names_out(), EMOTIONS, k=3)
    for emotion, group in terms.groupby("emotion"):
        assert all(term.startswith(emotion) for term in group["term"]), (emotion, list(group["term"]))


def test_grid_edges_and_convergence(fitted):
    splits, _, X = fitted
    assert at_grid_edge("Logistic regression", {"C": min(CS)}) and at_grid_edge("Multinomial NB", {"alpha": max(ALPHAS)})
    assert not at_grid_edge("Logistic regression", {"C": 1.0}) and not at_grid_edge("Nearest centroid", {})
    assert converged(logistic(1.0).fit(X, splits["train"].Y))
