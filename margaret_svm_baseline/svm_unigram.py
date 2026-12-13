"""Word-unigram SVM for SemEval-2018 Task 1, subtask E-c (the official baseline).

One linear SVM per emotion (one-vs-rest) on binary word-unigram features: each
feature is 1 if the word occurs in the tweet, else 0. No TF-IDF weighting: the
TF-IDF + LR / LinearSVC model is a separate experiment.
Follows the rules in DATA_GUIDE.md so results are comparable across models:
fit on train only, tune C on validation, score on test once.

Also reports two threshold variants of the same model (section 6), for the
discussion of how the decision cutoff trades Jaccard against macro-F1:

  default   predict an emotion when the SVM score > 0 (the usual SVM rule)
  jaccard   one cutoff per emotion, chosen to maximize Jaccard
  capped    as "jaccard", but every emotion must still be predicted at least
            MIN_RATE x as often as it really occurs, so none is switched off

Cutoffs are chosen on cross-validated scores from the TRAINING set only, so
validation stays an honest check and test is still scored once per variant.

    python prepare_data.py                          # once, from the repo root
    python margaret_svm_baseline/svm_unigram.py     # extra deps: pip install nltk
"""
from semeval_data import EMOTIONS, evaluate, load_splits
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from nltk.tokenize import TweetTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (classification_report, multilabel_confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

# This folder sits one level below the repo root, where semeval_data.py and out/ live.
# Put the root on the import path so the scripts run from any working directory.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
# candidate cutoffs on the SVM score
THRESHOLD_GRID = np.round(np.arange(-1.0, 1.5001, 0.025), 3)
MIN_RATE = 0.5      # "capped": predict each emotion >= 50% as often as it really occurs
CV_FOLDS = 5
_tok = TweetTokenizer(preserve_case=False,
                      reduce_len=True, strip_handles=False)


def tokenize(text):
    # Collapse URLs and user mentions so they don't become thousands of rare features.
    text = re.sub(r"https?://\S+", " URL ", text)
    text = re.sub(r"@\w+", " @USER ", text)
    return _tok.tokenize(text)


def build_model(C):
    # Binary bag of words: unigram presence/absence, words seen in < 2 tweets dropped.
    vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                          ngram_range=(1, 1), min_df=2, binary=True)
    # class_weight="balanced" because rare emotions (surprise, trust) are ~5% of tweets.
    svm = OneVsRestClassifier(
        LinearSVC(C=C, class_weight="balanced", max_iter=5000))
    return vec, svm


def oof_scores(X, Y, C, folds=CV_FOLDS):
    """Out-of-fold SVM scores on the training set: each tweet is scored by a model
    (vectorizer included) that never saw it. Used only to choose cutoffs."""
    scores = np.zeros(Y.shape)
    for tr, te in KFold(folds, shuffle=True, random_state=0).split(X):
        vec, svm = build_model(C)
        svm.fit(vec.fit_transform([X[i] for i in tr]), Y[tr])
        scores[te] = svm.decision_function(vec.transform([X[i] for i in te]))
    return scores


def per_tweet_jaccard(Y, P):
    inter, union = (Y & P).sum(1), (Y | P).sum(1)
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


def tune_thresholds(scores, Y, min_rate=None, passes=3):
    """One cutoff per emotion maximising mean Jaccard (coordinate ascent: tune one
    emotion at a time with the others fixed, repeat). With min_rate, an emotion's
    cutoff may not rise so high that it is predicted less than min_rate x its
    true frequency."""
    t = np.zeros(Y.shape[1])
    allowed = []
    for j in range(Y.shape[1]):
        grid = THRESHOLD_GRID
        if min_rate is not None:
            rate = np.array([(scores[:, j] > g).mean() for g in grid])
            grid = grid[rate >= min_rate * Y[:, j].mean()]
        allowed.append(grid)
    for _ in range(passes):
        for j in range(Y.shape[1]):
            best_g, best_val = t[j], -1.0
            for g in allowed[j]:
                t[j] = g
                val = per_tweet_jaccard(Y, (scores > t).astype(int)).mean()
                if val > best_val:
                    best_g, best_val = g, val
            t[j] = best_g
    return t


def per_emotion_scores(Y_true, Y_pred, Y_train):
    p, r, f1, support = precision_recall_fscore_support(
        Y_true, Y_pred, zero_division=0)
    return {emo: {"precision": float(p[j]), "recall": float(r[j]), "f1": float(f1[j]),
                  "test_support": int(support[j]), "predicted": int(Y_pred[:, j].sum()),
                  "train_share": float(Y_train[:, j].mean())}
            for j, emo in enumerate(EMOTIONS)}


def fmt(m):
    return f"Jaccard={m['jaccard']:.3f}  micro-F1={m['micro_f1']:.3f}  macro-F1={m['macro_f1']:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top", type=int, default=10,
                    help="top unigrams to show per emotion")
    ap.add_argument("--out", default=os.path.join(ROOT, "out",
                    "svm_unigram"), help="folder for predictions and metrics")
    args = ap.parse_args()

    splits = load_splits()
    X_tr, y_tr = splits["train"]
    X_val, y_val = splits["validation"]
    X_te, y_te = splits["test"]
    print(f"train={len(X_tr)}  validation={len(X_val)}  test={len(X_te)}")

    # 1) Tune C on validation with the official metric (Jaccard).
    best_C, best_acc = None, -1.0
    sweep = []
    print("\nTuning C on validation:")
    for C in C_GRID:
        vec, svm = build_model(C)
        svm.fit(vec.fit_transform(X_tr), y_tr)
        m = evaluate(y_val, svm.predict(vec.transform(X_val)))
        sweep.append({"C": C, **m})
        print(f"  C={C:<5} {fmt(m)}")
        if m["jaccard"] > best_acc:
            best_C, best_acc = C, m["jaccard"]
    print(f"Best C = {best_C}")

    # 2) Final model: fit on train only (DATA_GUIDE rule 1), score on test once.
    vec, svm = build_model(best_C)
    svm.fit(vec.fit_transform(X_tr), y_tr)
    val_metrics = evaluate(y_val, svm.predict(vec.transform(X_val)))
    y_pred = svm.predict(vec.transform(X_te))
    test_metrics = evaluate(y_te, y_pred)
    print(f"\n=== VALIDATION ===  {fmt(val_metrics)}")
    print(f"=== TEST ===        {fmt(test_metrics)}")

    # 3) How well each emotion is recognised.
    print("\nPer-emotion results (test):")
    print(classification_report(y_te, y_pred,
          target_names=EMOTIONS, zero_division=0, digits=3))
    print("Per-emotion confusion (test):")
    for emo, cm in zip(EMOTIONS, multilabel_confusion_matrix(y_te, y_pred)):
        (tn, fp), (fn, tp) = cm
        print(f"  {emo:<13} TN={tn:<5} FP={fp:<5} FN={fn:<5} TP={tp}")

    # 4) Which words the SVM relies on for each emotion.
    vocab = np.array(vec.get_feature_names_out())
    top_words = {}
    print(f"\nTop {args.top} unigrams per emotion:")
    for emo, est in zip(EMOTIONS, svm.estimators_):
        idx = np.argsort(est.coef_[0])[::-1][:args.top]
        top_words[emo] = [[str(vocab[i]), float(est.coef_[0][i])] for i in idx]
        print(f"  {emo:<13} {' '.join(vocab[idx])}")

    # Per-emotion test scores + how common each emotion is in train (for plots).
    per_emotion = per_emotion_scores(y_te, y_pred, y_tr)

    # 6) Threshold variants: same trained SVM, different per-emotion cutoffs,
    #    chosen on cross-validated TRAINING scores (never on validation or test).
    print(f"\nChoosing per-emotion cutoffs ({CV_FOLDS}-fold CV on train)...")
    oof = oof_scores(X_tr, y_tr, best_C)
    cutoffs = {"default": np.zeros(len(EMOTIONS)),
               "jaccard": tune_thresholds(oof, y_tr),
               "capped": tune_thresholds(oof, y_tr, min_rate=MIN_RATE)}
    s_val = svm.decision_function(vec.transform(X_val))
    s_te = svm.decision_function(vec.transform(X_te))
    variants, variant_preds = {}, {}
    print(f"\n{'variant':<9} {'validation':<52} test")
    for name, t in cutoffs.items():
        p_val, p_te = (s_val > t).astype(int), (s_te > t).astype(int)
        v, te = evaluate(y_val, p_val), evaluate(y_te, p_te)
        variants[name] = {"thresholds": dict(zip(EMOTIONS, t.tolist())),
                          "validation": v, "test": te,
                          "per_emotion_test": per_emotion_scores(y_te, p_te, y_tr)}
        variant_preds[name] = p_te
        print(f"{name:<9} {fmt(v):<52} {fmt(te)}")
    print("\nCutoffs per emotion (SVM score must exceed this):")
    print(f"  {'':<13}" + "".join(f"{n:>10}" for n in cutoffs))
    for j, emo in enumerate(EMOTIONS):
        print(f"  {emo:<13}" +
              "".join(f"{cutoffs[n][j]:>10.3f}" for n in cutoffs))

    # 5) Save predictions + metrics. out/ is git-ignored: predictions contain tweets,
    #    which the dataset's terms forbid redistributing.
    os.makedirs(args.out, exist_ok=True)
    gold = pd.DataFrame(y_te, columns=[f"gold_{e}" for e in EMOTIONS])
    for name, preds in variant_preds.items():
        suffix = "" if name == "default" else f"_{name}"
        pred = pd.DataFrame(preds, columns=[f"pred_{e}" for e in EMOTIONS])
        pd.concat([pd.Series(X_te, name="Tweet"), gold, pred], axis=1).to_csv(
            os.path.join(args.out, f"test_predictions{suffix}.tsv"), sep="\t", index=False)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"model": "svm_unigram", "C": best_C,
                   "validation": val_metrics, "test": test_metrics,
                   "c_sweep_validation": sweep, "per_emotion_test": per_emotion,
                   "top_words": top_words, "min_rate": MIN_RATE,
                   "threshold_variants": variants}, f, indent=2)
    print(f"\nPredictions and metrics written to {args.out}/")


if __name__ == "__main__":
    main()
