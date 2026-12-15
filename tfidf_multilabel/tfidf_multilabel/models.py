"""One-vs-rest models for multi-label emotion tagging.

Every model gives each (tweet, emotion) pair a score; a threshold chosen on the
validation split turns the scores into 0/1 predictions. Each emotion is its own
binary problem. Scores are log-odds for the NB models and logistic regression
and cosine similarity for the centroids. Settings (alpha, C) are shared by all 11 emotions.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.preprocessing import normalize

ALPHAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
CS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
MAX_ITER = 2000
BIG = 1e12  # score for an emotion with a single training class


class OneVsRest:
    """One copy of a binary classifier per emotion. An emotion that is always (or never) present in the
    training rows gets a constant score of +BIG (or -BIG)."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, Y):
        Y = np.asarray(Y)
        self.models_ = []
        for j in range(Y.shape[1]):
            y = Y[:, j]
            if y.min() == y.max():
                self.models_.append(float(y[0]))
            else:
                self.models_.append(clone(self.estimator).fit(X, y))
        return self

    def scores(self, X):
        """Log-odds of each emotion (the decision value before the sigmoid).
        A shared threshold on log-odds is the same as a shared threshold on
        probability, but log-odds do not round to exactly 0 or 1."""
        out = np.empty((X.shape[0], len(self.models_)))
        for j, model in enumerate(self.models_):
            if isinstance(model, float):
                out[:, j] = BIG if model else -BIG
            elif hasattr(model, "decision_function"):
                out[:, j] = model.decision_function(X)
            else:
                jll = model.predict_joint_log_proba(X)
                out[:, j] = jll[:, 1] - jll[:, 0]
        return out


class EmotionCentroids:
    """Rocchio-style scores: the cosine similarity between a tweet and the mean
    (length-normalised) vector of the training tweets that carry each emotion.
    It has nothing to tune."""

    def fit(self, X, Y):
        Y = np.asarray(Y, dtype=float)
        Xn = normalize(sp.csr_matrix(X))
        self.centroids_ = normalize(sp.csr_matrix(Y.T) @ Xn)
        return self

    def scores(self, X):
        return np.asarray((normalize(sp.csr_matrix(X)) @ self.centroids_.T).todense())


def logistic(c):
    return OneVsRest(LogisticRegression(C=c, class_weight="balanced", solver="liblinear",
                                         max_iter=MAX_ITER, random_state=0))


def model_grid(alphas=ALPHAS, cs=CS):
    """{model name: [(params, factory), ...]}. A factory makes a fresh model."""
    return {
        "Multinomial NB": [({"alpha": a}, lambda a=a: OneVsRest(MultinomialNB(alpha=a))) for a in alphas],
        "Bernoulli NB": [({"alpha": a}, lambda a=a: OneVsRest(BernoulliNB(alpha=a, binarize=0.0)))
                         for a in alphas],
        "Nearest centroid": [({}, EmotionCentroids)],
        "Logistic regression": [({"C": c}, lambda c=c: logistic(c)) for c in cs],
    }


def nb_pair(alpha):
    """Multinomial and complement NB with the same smoothing (for the check
    that they rank tweets the same way within each emotion)."""
    return OneVsRest(MultinomialNB(alpha=alpha)), OneVsRest(ComplementNB(alpha=alpha))


def at_grid_edge(name, params, alphas=ALPHAS, cs=CS):
    """True when the chosen value is the smallest or largest one tried."""
    if "alpha" in params:
        return params["alpha"] in (min(alphas), max(alphas))
    if "C" in params:
        return params["C"] in (min(cs), max(cs))
    return False


def converged(model):
    """False if any per-emotion logistic regression hit the iteration limit."""
    for m in getattr(model, "models_", []):
        n_iter = getattr(m, "n_iter_", None)
        if n_iter is not None and np.max(n_iter) >= m.max_iter:
            return False
    return True


def term_scores(model, n_terms):
    """(11, n_terms): how strongly each term points towards each emotion."""
    if isinstance(model, EmotionCentroids):
        C = np.asarray(model.centroids_.todense())
        others = (C.sum(axis=0, keepdims=True) - C) / max(C.shape[0] - 1, 1)
        return C - others
    rows = []
    for m in model.models_:
        if isinstance(m, float):
            rows.append(np.zeros(n_terms))
        elif isinstance(m, LogisticRegression):
            rows.append(m.coef_[0])
        elif isinstance(m, BernoulliNB):
            p = np.exp(m.feature_log_prob_)
            logit = np.log(p) - np.log1p(-p)
            rows.append(logit[1] - logit[0])
        else:  # multinomial or complement NB: log P(term | emotion) - log P(term | not emotion)
            rows.append(m.feature_log_prob_[1] - m.feature_log_prob_[0])
    return np.vstack(rows)
