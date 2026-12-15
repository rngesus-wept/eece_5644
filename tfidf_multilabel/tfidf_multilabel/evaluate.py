"""Multi-label scoring that reproduces semeval_data.evaluate() exactly.

evaluate() reports
  jaccard  : mean over tweets of |gold & pred| / |gold | pred|, 1.0 when both are empty
  micro_f1 : 2 TP / (2 TP + FP + FN) pooled over all emotions, 0 when that is 0/0
  macro_f1 : the same F1 per emotion (0 when 0/0), averaged over all 11 emotions
Here each tweet is reduced to its own Jaccard and its TP/FP/FN per emotion, so a
bootstrap resample or a swap between two models is a weighted sum of tweets.
"""
import numpy as np
import pandas as pd

from .models import term_scores

METRICS = ("jaccard", "micro_f1", "macro_f1")


def pieces(Y_true, Y_pred):
    """Per-tweet Jaccard (n,) and per-tweet, per-emotion TP, FP, FN (n, k)."""
    T = np.asarray(Y_true, dtype=int).astype(bool)
    P = np.asarray(Y_pred, dtype=int).astype(bool)
    inter = (T & P).sum(axis=1)
    union = (T | P).sum(axis=1)
    jac = np.divide(inter, union, out=np.ones(len(T)), where=union > 0)
    return jac, (T & P).astype(float), (~T & P).astype(float), (T & ~P).astype(float)


def _f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)


def from_totals(jac_sum, n, tp, fp, fn):
    """Metrics from summed pieces. tp/fp/fn are (..., k) sums over tweets."""
    return np.stack([jac_sum / n, _f1(tp.sum(-1), fp.sum(-1), fn.sum(-1)), _f1(tp, fp, fn).mean(-1)], axis=-1)


def weighted(W, parts):
    """Metrics for each row of weights W (r, n): row r counts tweet i W[r, i] times."""
    jac, TP, FP, FN = parts
    return from_totals(W @ jac, W.sum(axis=1), W @ TP, W @ FP, W @ FN)


def point(Y_true, Y_pred):
    jac, TP, FP, FN = pieces(Y_true, Y_pred)
    values = from_totals(jac.sum(), len(jac), TP.sum(0), FP.sum(0), FN.sum(0))
    return dict(zip(METRICS, map(float, values)))


def resample_weights(n, reps, seed=0):
    """(reps, n) counts of each tweet in each bootstrap resample. The same seed
    gives the same resamples, so every model is scored on the same draws."""
    rng = np.random.default_rng(seed)
    W = np.empty((reps, n))
    for r in range(reps):
        W[r] = np.bincount(rng.integers(0, n, n), minlength=n)
    return W


def bootstrap(Y_true, Y_pred, W, level=0.95):
    """Percentile intervals for the three metrics: {metric: (low, high)}."""
    draws = weighted(W, pieces(Y_true, Y_pred))
    tail = (1 - level) / 2
    low, high = np.quantile(draws, [tail, 1 - tail], axis=0)
    return {m: (float(lo), float(hi)) for m, lo, hi in zip(METRICS, low, high)}


def swap_weights(n, reps, seed=0):
    """(reps, n) 0/1 masks: 1 means the two models swap that tweet's predictions."""
    return np.random.default_rng(seed).integers(0, 2, (reps, n)).astype(float)


def swapped(a, b, S):
    """Metrics of the two models after swapping the tweets marked in each row of
    S: A' = A + S (B - A) and B' = B - S (B - A), summed over tweets."""
    n = len(a[0])
    d = [pb - pa for pa, pb in zip(a, b)]
    moved = [S @ di for di in d]
    sums_a = [p.sum(0) for p in a]
    sums_b = [p.sum(0) for p in b]
    perm_a = from_totals(sums_a[0] + moved[0], n, *(s + m for s, m in zip(sums_a[1:], moved[1:])))
    perm_b = from_totals(sums_b[0] - moved[0], n, *(s - m for s, m in zip(sums_b[1:], moved[1:])))
    return perm_a, perm_b


def paired(Y_true, pred_a, pred_b, W, S, level=0.95):
    """A minus B on each metric: the observed difference, a paired bootstrap
    interval (both models on the same resamples), and a two-sided paired
    permutation p-value (each tweet's two predictions swapped at random)."""
    a, b = pieces(Y_true, pred_a), pieces(Y_true, pred_b)
    observed = np.array(list(point(Y_true, pred_a).values())) - np.array(list(point(Y_true, pred_b).values()))
    boot = weighted(W, a) - weighted(W, b)
    tail = (1 - level) / 2
    low, high = np.quantile(boot, [tail, 1 - tail], axis=0)
    perm_a, perm_b = swapped(a, b, S)
    perm = perm_a - perm_b
    p = (1 + (np.abs(perm) >= np.abs(observed) - 1e-12).sum(axis=0)) / (len(S) + 1)
    return [{"metric": m, "difference": float(observed[i]), "diff_low": float(low[i]),
             "diff_high": float(high[i]), "p_value": float(p[i])} for i, m in enumerate(METRICS)]


def holm(p):
    """Holm-adjusted p-values (family-wise error) for one family of tests."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def per_emotion(Y_true, Y_pred, emotions):
    _, TP, FP, FN = pieces(Y_true, Y_pred)
    tp, fp, fn = TP.sum(0), FP.sum(0), FN.sum(0)
    return pd.DataFrame({
        "emotion": emotions,
        "precision": np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0),
        "recall": np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0),
        "f1": _f1(tp, fp, fn),
        "support": (tp + fn).astype(int),
        "predicted": (tp + fp).astype(int),
    })


def top_terms(model, terms, emotions, k=20):
    """The k terms that point most strongly to each emotion."""
    weights = term_scores(model, len(terms))
    terms = np.asarray(terms)
    rows = []
    for emotion, row in zip(emotions, weights):
        for rank, j in enumerate(np.argsort(row)[::-1][:k], start=1):
            rows.append({"emotion": emotion, "rank": rank, "term": terms[j], "score": float(row[j])})
    return pd.DataFrame(rows)
