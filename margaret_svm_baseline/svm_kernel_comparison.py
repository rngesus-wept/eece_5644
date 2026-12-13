"""Kernel comparison for the word-unigram SVM: justifies the linear kernel.

This is a side experiment, not a model we report test scores for. It checks
whether a nonlinear kernel (RBF, polynomial) beats the linear SVM used in
svm_unigram.py, with the same binary unigram features and class weighting.

Trains on the training set and scores on the VALIDATION set only. The test
split is never used or scored, so this does not count as tuning on test
(DATA_GUIDE.md rule 3).

    python margaret_svm_baseline/svm_unigram.py             # first: picks the linear SVM's C
    python margaret_svm_baseline/svm_kernel_comparison.py   # ~5-10 minutes on a laptop
"""
import argparse
import json
import os
import sys
import time

from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC

# This folder sits one level below the repo root, where semeval_data.py and out/ live.
# Put the root on the import path so the scripts run from any working directory.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from semeval_data import evaluate, load_splits
from svm_unigram import build_model   # same folder as this script

C_GRID = [0.1, 0.3, 1, 3, 10, 30]
# Gamma only exists for nonlinear kernels. With binary unigram features the squared
# distance between two tweets = number of words in one but not the other (typically
# ~10-40), so gamma around 0.003-0.3 covers "almost linear" to "memorize each
# training tweet".
GAMMA_GRID = [0.003, 0.01, 0.03, 0.1, 0.3]


def run(name, model, A_tr, y_tr, A_val, y_val, **params):
    t = time.time()
    model.fit(A_tr, y_tr)
    secs = time.time() - t
    m = evaluate(y_val, model.predict(A_val))
    p = "  ".join(f"{k}={v:<5}" for k, v in params.items())
    print(f"{name:<7} {p:<24} Jaccard={m['jaccard']:.3f}  micro-F1={m['micro_f1']:.3f}  "
          f"macro-F1={m['macro_f1']:.3f}  ({secs:.1f}s)", flush=True)
    return {"kernel": name, **params, **m, "fit_seconds": round(secs, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "svm_kernel_comparison"))
    ap.add_argument("--metrics", default=os.path.join(ROOT, "out", "svm_unigram", "metrics.json"),
                    help="svm_unigram.py results, for the linear SVM's chosen C")
    args = ap.parse_args()

    # Compare against the linear SVM exactly as svm_unigram.py chose it.
    if not os.path.exists(args.metrics):
        raise SystemExit(f"{args.metrics} not found. Run `python margaret_svm_baseline/svm_unigram.py` first.")
    with open(args.metrics) as f:
        linear_c = json.load(f)["C"]

    splits = load_splits()
    X_tr, y_tr = splits["train"]
    X_val, y_val = splits["validation"]

    # Same features as svm_unigram.py; fit the vectorizer once on train.
    vec, linear = build_model(linear_c)
    A_tr, A_val = vec.fit_transform(X_tr), vec.transform(X_val)

    results = [run("linear", linear, A_tr, y_tr, A_val, y_val, C=linear_c)]

    def svc(**kw):
        return OneVsRestClassifier(SVC(class_weight="balanced", **kw), n_jobs=-1)

    for C in C_GRID:
        for g in GAMMA_GRID:
            results.append(run("rbf", svc(kernel="rbf", C=C, gamma=g),
                               A_tr, y_tr, A_val, y_val, C=C, gamma=g))
    for C in C_GRID:
        results.append(run("poly", svc(kernel="poly", degree=2, C=C, gamma="scale"),
                           A_tr, y_tr, A_val, y_val, C=C, degree=2))

    print("\nBest per kernel (validation Jaccard):")
    for k in ("linear", "rbf", "poly"):
        best = max((r for r in results if r["kernel"] == k), key=lambda r: r["jaccard"])
        params = {p: best[p] for p in ("C", "gamma", "degree") if p in best}
        print(f"  {k:<7} {params}  Jaccard={best['jaccard']:.3f}  macro-F1={best['macro_f1']:.3f}  "
              f"({best['fit_seconds']}s)")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "validation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {args.out}/validation_results.json")


if __name__ == "__main__":
    main()
