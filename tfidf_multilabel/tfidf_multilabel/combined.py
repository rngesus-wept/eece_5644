"""The combined TF-IDF model: four models per emotion, a second stage, and a set-valued decision.

    python -m tfidf_multilabel.combined                  validation only, the test split is dropped
    python -m tfidf_multilabel.combined --score-test     also scores the test split

1. Features: TF-IDF on tweet-aware words and word pairs, plus character 2-5 grams.
2. First stage: logistic regression, logistic regression on naive Bayes log-count-ratio
   features, multinomial NB and Bernoulli NB, each one-vs-rest over the 11 emotions.
3. Second stage: one logistic regression per emotion that reads all 44 first-stage scores. It is
   fitted on out-of-fold scores, so no training tweet is scored by a model that saw it.
4. Decision: the set of emotions with the highest expected Jaccard, out of all 2^11.

Everything is fitted on train only. The settings below were fixed before the test split was scored.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import FeatureUnion

from . import data, plots
from .evaluate import METRICS, bootstrap, holm, paired, per_emotion, point, resample_weights, swap_weights

NAME = "Combined model"
BASELINES = {"Multinomial NB": "multinomial_nb", "Bernoulli NB": "bernoulli_nb",
             "Nearest centroid": "nearest_centroid", "Logistic regression": "logistic_regression"}

# Locked settings.
FIRST_STAGE = (("lr", 3.0), ("nblr", 1.0), ("mnb", 0.1), ("bnb", 0.3))  # C, C, alpha, alpha
RATIO_ALPHA = 0.1      # smoothing of the log-count ratio in nblr
SECOND_STAGE_C = 0.1
FOLDS = 5
GAMMA, PRIOR = 0.5, 1.0  # how much the training frequency of an emotion set counts, and its smoothing

_TOKEN = re.compile(r"[#@]?\w+(?:['’]\w+)?|[\U0001F000-\U0001FAFF☀-➿]|[!?]+|[:;=]['\-]?[)(DPp/\\|]")
_NEGATION = re.compile(r"^(not|no|never|cannot|nothing|nobody|without|\w+n['’]t)$")


def tokenise(text):
    """Words, emoji, emoticons and runs of ! or ?. Hashtags are kept with and without '#', letters
    repeated three or more times are cut to two, and up to three words after a negation also give
    a 'not_' copy."""
    text = re.sub(r"https?://\S+", " ", text.lower().replace("\\n", " "))
    text = re.sub(r"@\w+", "@user", text)
    text = re.sub(r"(\w)\1{2,}", r"\1\1", text)
    out, left = [], 0
    for w in _TOKEN.findall(text):
        if w[0] == "#" and len(w) > 1:
            out += [w, w[1:]]
            continue
        out.append(w)
        if _NEGATION.match(w):
            left = 3
        elif w[0] in "!?":
            left = 0
        elif left and w[0].isalpha():
            out.append("not_" + w)
            left -= 1
    return out


def vectoriser():
    shared = dict(sublinear_tf=True, min_df=2)
    return FeatureUnion([
        ("word", TfidfVectorizer(tokenizer=tokenise, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                                 **shared)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), strip_accents="unicode", **shared)),
    ])


def _log_count_ratio(X, y):
    p = RATIO_ALPHA + np.asarray(X[y == 1].sum(0)).ravel()
    q = RATIO_ALPHA + np.asarray(X[y == 0].sum(0)).ravel()
    return np.log((p / p.sum()) / (q / q.sum()))


def _fit_score(kind, value, X, y, X_new):
    """Fit one model for one emotion and score X_new."""
    if kind in ("lr", "nblr"):
        if kind == "nblr":
            D = sp.diags(_log_count_ratio(X, y))
            X, X_new = (X @ D).tocsr(), (X_new @ D).tocsr()
        model = LogisticRegression(C=value, class_weight="balanced", solver="liblinear", max_iter=2000)
        return model.fit(X, y).decision_function(X_new)
    model = (MultinomialNB if kind == "mnb" else BernoulliNB)(alpha=value).fit(X, y)
    joint = model.predict_joint_log_proba(X_new)
    return joint[:, 1] - joint[:, 0]


def _first_stage(parallel, text, Y, new_text):
    """(len(new_text), 4 x 11) first-stage scores from models fitted on (text, Y)."""
    vec = vectoriser()
    X, X_new = vec.fit_transform(text).tocsr(), vec.transform(new_text).tocsr()
    return np.column_stack(parallel(delayed(_fit_score)(kind, value, X, Y[:, j], X_new)
                                    for kind, value in FIRST_STAGE for j in range(Y.shape[1])))


def emotion_sets(k):
    """All 2^k label sets, (2^k, k); bit j of the row number is emotion j."""
    return (np.arange(2 ** k)[:, None] >> np.arange(k)) & 1


def best_set(log_odds, Y_train):
    """For each tweet, the set of emotions with the highest expected Jaccard.

    The chance of a set is the product of the per-emotion chances, times (how often the set occurs in
    train / how often it would if emotions were independent) ** GAMMA. Predicting no emotion is allowed.
    """
    k = Y_train.shape[1]
    sets = emotion_sets(k)
    inter = sets @ sets.T
    union = sets.sum(1)[:, None] + sets.sum(1)[None, :] - inter
    jaccard = np.where(union == 0, 1.0, inter / np.maximum(union, 1))

    eps = 1e-6
    share = np.clip(Y_train.mean(0), eps, 1 - eps)
    P = np.clip(expit(log_odds), eps, 1 - eps)
    independent = np.exp(sets @ np.log(share) + (1 - sets) @ np.log(1 - share))
    seen = np.bincount(Y_train @ (1 << np.arange(k)), minlength=2 ** k) / len(Y_train)
    log_chance = np.log(P) @ sets.T + np.log(1 - P) @ (1 - sets).T
    log_chance += GAMMA * np.log((seen + PRIOR * independent) / ((1 + PRIOR) * independent))
    chance = np.exp(log_chance - log_chance.max(1, keepdims=True))
    chance /= chance.sum(1, keepdims=True)
    return sets[(chance @ jaccard).argmax(1)]


def fit_predict(train, new_texts, jobs=-1, seed=0):
    """Fit on train and return 0/1 predictions for each array of texts in new_texts."""
    Y = train.Y
    joined = np.concatenate(new_texts)
    with Parallel(n_jobs=jobs, max_nbytes=None) as parallel:
        held_out = np.zeros((len(Y), len(FIRST_STAGE) * Y.shape[1]))
        for fit, held in KFold(FOLDS, shuffle=True, random_state=seed).split(Y):
            held_out[held] = _first_stage(parallel, train.text[fit], Y[fit], train.text[held])
        new = _first_stage(parallel, train.text, Y, joined)
    scale = held_out.std(0)  # puts the 44 scores on one scale, so the second stage's penalty treats them alike
    log_odds = np.column_stack([
        LogisticRegression(C=SECOND_STAGE_C, max_iter=3000).fit(held_out / scale, Y[:, j])
        .decision_function(new / scale) for j in range(Y.shape[1])])
    pred = best_set(log_odds, Y)
    return np.split(pred, np.cumsum([len(t) for t in new_texts])[:-1])


def show(name, scores):
    print(f"{name}: " + ", ".join(f"{m} {scores[m]:.4f}" for m in METRICS))


def main(argv=None, team=None, splits=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--team-repo", default=data.default_team_repo())
    p.add_argument("--out", default="results/semeval_ec",
                   help="folder of a finished tfidf_multilabel.run, whose saved predictions are compared against")
    p.add_argument("--score-test", action="store_true", help="score the test split (final model only)")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args(argv)
    started, out = time.perf_counter(), Path(args.out)

    team = team or data.import_team_module(args.team_repo)
    emotions = list(team.EMOTIONS)
    splits = dict(splits or data.load_team_splits(team))
    if not args.score_test:
        splits.pop("test")
    train, val, test = splits["train"], splits["validation"], splits.get("test")

    preds = fit_predict(train, [val.text] + ([test.text] if test else []), args.jobs, args.seed)
    val_scores = team.evaluate(val.Y, preds[0])
    show("validation", val_scores)
    if test is None:
        return val_scores, preds[0]

    pred = preds[1]
    predictions = pd.DataFrame(pred, columns=[f"combined_model__{e}" for e in emotions])
    predictions.insert(0, "ID", test.ids)
    predictions.to_csv(out / "combined_predictions_test.csv", index=False)

    scores, mine = team.evaluate(test.Y, pred), point(test.Y, pred)
    assert all(np.isclose(scores[m], mine[m], rtol=0, atol=1e-12) for m in METRICS), (scores, mine)
    W = resample_weights(len(test), args.bootstrap, args.seed)
    S = swap_weights(len(test), args.bootstrap, args.seed + 1)
    ci = bootstrap(test.Y, pred, W)
    row = {"model": NAME, "thresholds": "best set", "features": "tweet words 1+2gram+char",
           "params": json.dumps({"first_stage": dict(FIRST_STAGE), "second_stage_C": SECOND_STAGE_C}),
           **{f"val_{m}": val_scores[m] for m in METRICS}, **{m: scores[m] for m in METRICS},
           **{f"{m}_{end}": ci[m][i] for m in METRICS for i, end in enumerate(("low", "high"))}}
    pd.DataFrame([row]).to_csv(out / "combined_test_metrics.csv", index=False)
    emotion_rows = per_emotion(test.Y, pred, emotions).assign(model=NAME, thresholds="best set")
    emotion_rows = emotion_rows[["model", "thresholds", "emotion", "precision", "recall", "f1", "support", "predicted"]]
    emotion_rows.to_csv(out / "combined_per_emotion.csv", index=False)

    # Paired comparison with the saved predictions of the single models (shared threshold).
    saved = pd.read_csv(out / "predictions_test.csv")
    assert list(saved["ID"]) == list(test.ids)
    pairs = []
    for name, slug in BASELINES.items():
        other = saved[[f"{slug}__{e}" for e in emotions]].to_numpy()
        pairs += [{"model_a": NAME, "model_b": name, **r} for r in paired(test.Y, pred, other, W, S)]
    pairs = pd.DataFrame(pairs)
    pairs["p_holm"] = pairs.groupby("metric")["p_value"].transform(holm)
    pairs.to_csv(out / "combined_pairwise_tests.csv", index=False)

    metrics = pd.read_csv(out / "test_metrics.csv")
    rows = pd.concat([pd.DataFrame([row]), metrics[metrics["thresholds"].isin(["shared", "constant"])]])
    plots.model_intervals(rows, len(test), out / "combined_models.png", title="Test scores by model")
    single = pd.read_csv(out / "per_emotion.csv")
    plots.emotion_f1(pd.concat([emotion_rows, single[single["thresholds"] == "shared"]]), [NAME, *BASELINES],
                     emotions, out / "combined_per_emotion_f1.png", title="Test F1 per emotion")

    show("test", scores)
    print(f"wrote combined_* files to {out}/ in {time.perf_counter() - started:.0f}s")
    return val_scores, preds[0]


if __name__ == "__main__":
    main()
