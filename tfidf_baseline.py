"""TF-IDF baselines on SemEval-2018 Task 1, subtask 5 (E-c), English.

Multi-label emotion classification: each tweet gets 0..11 of the emotions below
(0 = "neutral / no emotion"). Each emotion is trained as its own binary
classifier (one-vs-rest).

Data: the .arrow files created by `python prepare_data.py` (loaded through
semeval_data.py), i.e.

    semeval2018_task1/subtask5.english/
        dataset_dict.json
        train/data-00000-of-00001.arrow
        validation/data-00000-of-00001.arrow
        test/data-00000-of-00001.arrow

Usage:
    python tfidf_baseline.py                       # default path above
    python tfidf_baseline.py /path/to/subtask5.english
"""

import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from semeval_data import DATA_DIR, EMOTIONS, evaluate as score, load_splits, labels_to_names


def describe(splits):
    print(f"{'split':<11}{'rows':>6}{'neutral':>9}{'avg labels':>12}")
    for name, (texts, Y) in splits.items():
        neutral = int((Y.sum(axis=1) == 0).sum())
        print(f"{name:<11}{len(texts):>6}{neutral:>9}{Y.sum(axis=1).mean():>12.2f}")
    total = sum(len(t) for t, _ in splits.values())
    print(f"{'total':<11}{total:>6}\n")

    _, Y_train = splits["train"]
    print("Train tweets per emotion:")
    for emo, count in sorted(zip(EMOTIONS, Y_train.sum(axis=0)), key=lambda x: -x[1]):
        print(f"  {emo:<13}{count:>5}  ({count / len(Y_train):.1%})")
    print()


def fmt(s):
    return "  ".join(f"{k}={v:.3f}" for k, v in s.items())


# --------------------------------------------------------------------------- #
# 3. TF-IDF + linear classifiers
# --------------------------------------------------------------------------- #
def make_vectorizer(ngram_range):
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=ngram_range,
        min_df=2,            # drop words seen in only one tweet
        sublinear_tf=True,   # 1 + log(tf)
        token_pattern=r"(?u)[#@]?\w[\w']*",  # keep #hashtags and @mentions
    )


def make_model(kind, C):
    if kind == "logreg":
        base = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    else:  # "linearsvc"
        base = LinearSVC(C=C, class_weight="balanced", max_iter=20000)
    return OneVsRestClassifier(base)


def run(splits, kind, ngram_range, Cs=(0.1, 0.3, 1.0, 3.0, 10.0)):
    X_tr_txt, Y_tr = splits["train"]
    X_va_txt, Y_va = splits["validation"]
    X_te_txt, Y_te = splits["test"]

    # Fit TF-IDF on train only, so no vocabulary/IDF leaks from val/test.
    vec = make_vectorizer(ngram_range)
    X_tr = vec.fit_transform(X_tr_txt)
    X_va = vec.transform(X_va_txt)
    X_te = vec.transform(X_te_txt)

    # Pick C on the validation split by Jaccard.
    best_C, best_val = None, None
    for C in Cs:
        val = score(Y_va, make_model(kind, C).fit(X_tr, Y_tr).predict(X_va))
        if best_val is None or val["jaccard"] > best_val["jaccard"]:
            best_C, best_val = C, val

    # Final model with the chosen C, evaluated once on test.
    model = make_model(kind, best_C).fit(X_tr, Y_tr)
    test = score(Y_te, model.predict(X_te))

    label = f"{kind} ngrams={ngram_range}"
    print(f"{label:<30} vocab={X_tr.shape[1]:>6}  best C={best_C}")
    print(f"{'':<30} val:  {fmt(best_val)}")
    print(f"{'':<30} test: {fmt(test)}\n")
    return model, vec


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR
    splits = load_splits(data_dir)
    describe(splits)

    # Official baseline from the proposal: SVM on word unigrams.
    run(splits, "linearsvc", (1, 1))
    # TF-IDF variants for the ML-vs-DL-vs-Transformer-vs-LLM comparison.
    run(splits, "linearsvc", (1, 2))
    model, vec = run(splits, "logreg", (1, 2))

    # Example: predict emotions for new text.
    tweets = ["I can't wait for tomorrow, this is going to be amazing!",
              "Stuck in traffic again. Absolutely furious."]
    for tweet, row in zip(tweets, model.predict(vec.transform(tweets))):
        print(f"{tweet!r} -> {labels_to_names(row)}")


if __name__ == "__main__":
    main()
