"""Choosing settings and thresholds on the validation split.

Every model is fitted on train only. On validation it gets
  * one shared threshold for all emotions, the one with the best Jaccard (primary)
  * one threshold per emotion, each with the best F1 for its emotion (secondary)
A tweet is tagged with every emotion whose score is >= the threshold; tagging
nothing (neutral) is allowed. Both searches try every distinct cut point.
"""
import itertools
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from .evaluate import point
from .models import converged


def _cut(s_desc, k):
    """Threshold that keeps entries 0..k of the descending scores."""
    if k == len(s_desc) - 1:
        return float(s_desc[k])
    t = s_desc[k + 1] + (s_desc[k] - s_desc[k + 1]) / 2
    return float(t if t > s_desc[k + 1] else s_desc[k])


def predict(S, t):
    return (np.asarray(S) >= np.asarray(t)).astype(int)


def best_shared_threshold(S, Y):
    """(threshold, validation Jaccard) maximising mean per-tweet Jaccard."""
    S, Y = np.asarray(S, dtype=float), np.asarray(Y, dtype=int)
    n, k = S.shape
    flat, gold = S.ravel(), Y.ravel()
    tweet = np.repeat(np.arange(n), k)
    order = np.argsort(-flat, kind="stable")
    s, g, tw = flat[order], gold[order], tweet[order]
    # How many of its own entries (and gold entries) each tweet has once this entry is in.
    pos = np.arange(n * k)
    by_tweet = np.lexsort((pos, tw))
    tw2, g2 = tw[by_tweet], g[by_tweet]
    starts = np.r_[0, np.flatnonzero(np.diff(tw2)) + 1]
    lengths = np.diff(np.r_[starts, len(tw2)])
    pred2 = pos - np.repeat(starts, lengths) + 1
    cg = np.cumsum(g2)
    inter2 = cg - np.repeat(cg[starts] - g2[starts], lengths)
    pred_after, inter_after = np.empty(n * k), np.empty(n * k)
    pred_after[by_tweet], inter_after[by_tweet] = pred2, inter2
    G = Y.sum(axis=1)[tw]

    def jac(inter, pred):
        union = G + pred - inter
        return np.divide(inter, union, out=np.ones_like(union, dtype=float), where=union > 0)

    delta = jac(inter_after, pred_after) - jac(inter_after - g, pred_after - 1)
    total = float((Y.sum(axis=1) == 0).sum()) + np.cumsum(delta)
    valid = np.r_[s[:-1] > s[1:], True]  # cut only between different scores
    candidates = np.r_[float((Y.sum(axis=1) == 0).sum()), total[valid]] / n
    best = int(np.argmax(candidates))  # ties go to the higher threshold
    if best == 0:
        return float("inf"), float(candidates[0])
    k_best = np.flatnonzero(valid)[best - 1]
    return _cut(s, k_best), float(candidates[best])


def best_emotion_thresholds(S, Y):
    """(thresholds (k,), validation F1 per emotion) maximising each emotion's F1."""
    S, Y = np.asarray(S, dtype=float), np.asarray(Y, dtype=int)
    thresholds, scores = [], []
    for j in range(S.shape[1]):
        order = np.argsort(-S[:, j], kind="stable")
        s, y = S[order, j], Y[order, j]
        tp = np.cumsum(y)
        f1 = 2 * tp / (y.sum() + np.arange(1, len(y) + 1))
        valid = np.r_[s[:-1] > s[1:], True]
        candidates = np.r_[0.0, f1[valid]]
        best = int(np.argmax(candidates))
        thresholds.append(float("inf") if best == 0 else _cut(s, np.flatnonzero(valid)[best - 1]))
        scores.append(float(candidates[best]))
    return np.array(thresholds), np.array(scores)


def best_constant(Y, emotions):
    """The single label set (out of all 2^k) with the best Jaccard on Y."""
    Y = np.asarray(Y, dtype=int)
    k = Y.shape[1]
    C = np.array(list(itertools.product([0, 1], repeat=k)))
    inter = Y @ C.T
    union = Y.sum(1, keepdims=True) + C.sum(1) - inter
    jac = np.divide(inter, union, out=np.ones(inter.shape), where=union > 0).mean(axis=0)
    best = int(np.argmax(jac))
    return C[best], float(jac[best]), [e for e, on in zip(emotions, C[best]) if on] or ["neutral"]


def _fit_scores(factory, X_fit, Y_fit, X_val):
    start = time.perf_counter()
    model = factory().fit(X_fit, Y_fit)
    seconds = time.perf_counter() - start
    return model.scores(X_val), seconds, converged(model)


def tune(S, Y, evaluate):
    """Both threshold rules on one set of validation scores."""
    t, jac = best_shared_threshold(S, Y)
    shared = evaluate(Y, predict(S, t))
    assert np.isclose(shared["jaccard"], jac), (shared["jaccard"], jac)
    te, _ = best_emotion_thresholds(S, Y)
    each = evaluate(Y, predict(S, te))
    return t, shared, te, each


def search(train, val, features, grid, evaluate, n_jobs=-1, log=print):
    """Score every feature set with every model setting on validation.

    The vectoriser is fitted on train only, so the vocabulary and the idf
    weights never see validation or test tweets.
    """
    configs = [(name, params, factory) for name, options in grid.items() for params, factory in options]
    rows = []
    for feature_name, vectorizer in features.items():
        started = time.perf_counter()
        vec = clone(vectorizer)
        X_fit = vec.fit_transform(train.text)
        X_val = vec.transform(val.text)
        results = Parallel(n_jobs=n_jobs, max_nbytes=None)(  # workers get writable copies
            delayed(_fit_scores)(factory, X_fit, train.Y, X_val) for _, _, factory in configs)
        for (name, params, _), (S, seconds, ok) in zip(configs, results):
            t, shared, te, each = tune(S, val.Y, evaluate)
            rows.append({
                "model": name, "features": feature_name, "params": json.dumps(params),
                "n_terms": X_fit.shape[1], "shared_threshold": t,
                **{f"val_{m}": v for m, v in shared.items()},
                **{f"val_{m}_per_emotion_thr": v for m, v in each.items()},
                "fit_seconds": seconds, "converged": ok,
            })
        log(f"  {feature_name}: {X_fit.shape[1]:,} terms, {len(configs)} settings, "
            f"{time.perf_counter() - started:.0f}s")
    return pd.DataFrame(rows)


def best_per_model(selection):
    """Best validation Jaccard (shared threshold) for each model. Ties go to the
    setting tried first, which is the cheaper feature set."""
    return selection.loc[selection.groupby("model", sort=False)["val_jaccard"].idxmax()].reset_index(drop=True)


def nb_equivalence(train, val, features, alphas, evaluate, nb_pair):
    """Multinomial vs complement NB, one-vs-rest, same alpha, on validation.

    With two classes complement NB's log-odds equal multinomial NB's minus the
    log prior ratio, a constant per emotion, so the order of tweets within each
    emotion should be identical. This checks that and compares the thresholds.
    """
    rows = []
    for feature_name, vectorizer in features.items():
        vec = clone(vectorizer)
        X_fit, X_val = vec.fit_transform(train.text), vec.transform(val.text)
        for alpha in alphas:
            mnb, cnb = (m.fit(X_fit, train.Y) for m in nb_pair(alpha))
            Sm, Sc = mnb.scores(X_val), cnb.scores(X_val)
            offset = Sc - Sm
            spread = float(np.max(offset.max(0) - offset.min(0)))
            scale = float(np.abs(Sm).max())
            m_shared_t, m_shared, tm, m_each = tune(Sm, val.Y, evaluate)
            c_shared_t, c_shared, tc, c_each = tune(Sc, val.Y, evaluate)
            rows.append({
                "features": feature_name, "alpha": alpha,
                "max_abs_log_odds": scale, "max_offset_spread_within_emotion": spread,
                "same_predictions_per_emotion_thr": bool(np.array_equal(predict(Sm, tm), predict(Sc, tc))),
                "same_predictions_shared_thr": bool(np.array_equal(predict(Sm, m_shared_t), predict(Sc, c_shared_t))),
                "mnb_val_jaccard_shared": m_shared["jaccard"], "cnb_val_jaccard_shared": c_shared["jaccard"],
                "mnb_val_jaccard_per_emotion_thr": m_each["jaccard"],
                "cnb_val_jaccard_per_emotion_thr": c_each["jaccard"],
                "mnb_val_macro_f1_per_emotion_thr": m_each["macro_f1"],
                "cnb_val_macro_f1_per_emotion_thr": c_each["macro_f1"],
            })
    return pd.DataFrame(rows)
