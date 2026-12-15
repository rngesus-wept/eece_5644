"""TF-IDF baselines for SemEval-2018 E-c (multi-label emotion tagging).

    python -m tfidf_multilabel.run --learning-curve --out results/semeval_ec

Rules this follows (team DATA_GUIDE.md):
  * fit on train only; choose features, settings and thresholds on validation
  * score the test set once per final model (per threshold rule), never to choose anything
  * report the team's metrics via semeval_data.evaluate()
"""
import argparse
import itertools
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from . import data, plots
from .evaluate import METRICS, bootstrap, holm, paired, per_emotion, point, resample_weights, swap_weights, top_terms
from .features import feature_sets, tokenisation_report
from .models import ALPHAS, CS, at_grid_edge, model_grid, nb_pair
from .select import best_constant, best_per_model, nb_equivalence, predict, search, tune

CURVE_FRACTIONS = (0.01, 0.03, 0.1, 0.3, 1.0)
CONSTANT = "Constant (best on validation)"
RULES = {"shared": "one shared threshold (best validation Jaccard)",
         "per-emotion": "one threshold per emotion (best validation F1 of that emotion)"}


def slug(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")


def floats(text):
    return tuple(float(v) for v in text.split(","))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--team-repo", default=data.default_team_repo(),
                   help="folder with the team's semeval_data.py (data from its prepare_data.py)")
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument("--max-features", type=int)
    p.add_argument("--no-char", action="store_true", help="drop the word+character n-gram feature set")
    p.add_argument("--alphas", type=floats, default=ALPHAS, help="comma list of NB smoothing values")
    p.add_argument("--cs", type=floats, default=CS, help="comma list of logistic regression C values")
    p.add_argument("--learning-curve", action="store_true")
    p.add_argument("--top-terms", type=int, default=20)
    p.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples and permutations")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--out", default="results/semeval_ec")
    return p.parse_args(argv)


def learning_curve(train, val, test, chosen, features, factories, evaluate, seed):
    """Test scores for each chosen model fitted on nested random subsets of train.

    Each model keeps the feature set and setting chosen on the full training set,
    but its shared threshold is re-tuned on validation at every size.
    """
    n, k = train.Y.shape
    order = np.random.default_rng(seed).permutation(n)
    floor = max(50, 10 * k)
    sizes = sorted({min(n, max(floor, int(round(f * n)))) for f in CURVE_FRACTIONS})
    rows = []
    for size in sizes:
        sub = train.take(np.sort(order[:size]))
        cache = {}
        for row in chosen.itertuples():
            if row.features not in cache:
                vec = clone(features[row.features])
                X = vec.fit_transform(sub.text)
                cache[row.features] = vec, X, vec.transform(val.text), vec.transform(test.text)
            vec, X, X_val, X_test = cache[row.features]
            model = factories[row.model, row.params]().fit(X, sub.Y)
            t, shared, _, _ = tune(model.scores(X_val), val.Y, evaluate)
            scored = evaluate(test.Y, predict(model.scores(X_test), t))
            rows.append({"model": row.model, "features": row.features, "params": row.params, "n_train": size,
                         "fewest_positives": int(sub.Y.sum(0).min()), "shared_threshold": t,
                         "val_jaccard": shared["jaccard"], **{m: scored[m] for m in METRICS}})
        print(f"  learning curve: {size:,} training tweets")
    return pd.DataFrame(rows)


def main(argv=None, team=None, splits=None):
    args = parse(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    team = team or data.import_team_module(args.team_repo)
    emotions, evaluate = list(team.EMOTIONS), team.evaluate
    splits = splits or data.load_team_splits(team)
    train, val, test = splits["train"], splits["validation"], splits["test"]
    checks = data.check(splits, emotions)
    (out / "data_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(f"{len(train):,} train, {len(val):,} validation, {len(test):,} test tweets, {len(emotions)} emotions")

    features = feature_sets(args.min_df, args.max_features, char=not args.no_char)
    grid = model_grid(args.alphas, args.cs)
    factories = {(name, json.dumps(params)): f for name, options in grid.items() for params, f in options}

    tokenisation_report({n: clone(v).fit(train.text) for n, v in features.items()}, train.text).to_csv(
        out / "tokenization.csv", index=False)
    print("checking multinomial vs complement NB on validation")
    nb_equivalence(train, val, features, args.alphas, evaluate, nb_pair).to_csv(out / "nb_equivalence.csv",
                                                                                 index=False)

    print(f"choosing on validation: {len(features)} feature sets x {len(factories)} model settings")
    selection = search(train, val, features, grid, evaluate, args.jobs)
    selection.to_csv(out / "selection.csv", index=False)
    chosen = best_per_model(selection)
    weighting = (selection.sort_values("val_jaccard", ascending=False, kind="stable")
                 .groupby(["model", "features"], sort=False).head(1)
                 .pivot(index="model", columns="features", values="val_jaccard")
                 .reindex(index=list(grid), columns=list(features)))
    weighting.to_csv(out / "weighting.csv")

    # Final models: fitted on train only, thresholds from validation, test scored once.
    W = resample_weights(len(test), args.bootstrap, args.seed)
    S = swap_weights(len(test), args.bootstrap, args.seed + 1)
    metrics, emotion_rows, threshold_rows, term_rows, primary = [], [], [], [], {}
    predictions = pd.DataFrame({"ID": test.ids})

    def record(model, rule, features_name, params, pred, val_scores, extra):
        scored = evaluate(test.Y, pred)
        mine = point(test.Y, pred)
        assert all(np.isclose(scored[m], mine[m], rtol=0, atol=1e-12) for m in METRICS), (scored, mine)
        ci = bootstrap(test.Y, pred, W)
        metrics.append({"model": model, "thresholds": rule, "features": features_name, "params": params,
                        **{f"val_{m}": val_scores[m] for m in METRICS}, **{m: scored[m] for m in METRICS},
                        **{f"{m}_{end}": ci[m][i] for m in METRICS for i, end in enumerate(("low", "high"))},
                        **extra})
        emotion_rows.append(per_emotion(test.Y, pred, emotions).assign(model=model, thresholds=rule))

    constant, constant_val, constant_names = best_constant(val.Y, emotions)
    const_pred = np.tile(constant, (len(test), 1))
    record(CONSTANT, "constant", "", json.dumps({"label_set": constant_names}), const_pred,
           evaluate(val.Y, np.tile(constant, (len(val), 1))), {"grid_edge": False})
    for j, e in enumerate(emotions):
        predictions[f"constant__{e}"] = const_pred[:, j]

    vectors = {}
    for row in chosen.itertuples():
        if row.features not in vectors:
            tick = time.perf_counter()
            vec = clone(features[row.features])
            X = vec.fit_transform(train.text)
            vectors[row.features] = vec, X, vec.transform(val.text), time.perf_counter() - tick
        vec, X, X_val, vectorize_seconds = vectors[row.features]
        tick = time.perf_counter()
        model = factories[row.model, row.params]().fit(X, train.Y)
        fit_seconds = time.perf_counter() - tick
        t, shared, te, each = tune(model.scores(X_val), val.Y, evaluate)
        assert np.isclose(shared["jaccard"], row.val_jaccard), "refit does not reproduce the selection run"
        tick = time.perf_counter()
        S_test = model.scores(vec.transform(test.text))
        predict_seconds = time.perf_counter() - tick
        extra = {"grid_edge": at_grid_edge(row.model, json.loads(row.params), args.alphas, args.cs),
                 "converged": row.converged, "n_terms": X.shape[1], "vectorize_seconds": vectorize_seconds,
                 "fit_seconds": fit_seconds, "predict_seconds": predict_seconds}
        shared_pred, each_pred = predict(S_test, t), predict(S_test, te)
        record(row.model, "shared", row.features, row.params, shared_pred, shared,
               {**extra, "shared_threshold": t})
        record(row.model, "per-emotion", row.features, row.params, each_pred, each, extra)
        primary[row.model] = shared_pred
        for j, e in enumerate(emotions):
            predictions[f"{slug(row.model)}__{e}"] = shared_pred[:, j]
        for j, e in enumerate(emotions):
            predictions[f"{slug(row.model)}_per_emotion_thr__{e}"] = each_pred[:, j]
        threshold_rows += [{"model": row.model, "emotion": e, "shared_threshold": t, "per_emotion_threshold": v}
                           for e, v in zip(emotions, te)]
        term_rows.append(top_terms(model, vec.get_feature_names_out(), emotions, args.top_terms)
                         .assign(model=row.model))

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    predictions.to_csv(out / "predictions_test.csv", index=False)
    per_emo = pd.concat(emotion_rows)[["model", "thresholds", "emotion", "precision", "recall", "f1",
                                       "support", "predicted"]]
    per_emo.to_csv(out / "per_emotion.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(out / "thresholds.csv", index=False)
    pd.concat(term_rows)[["model", "emotion", "rank", "term", "score"]].to_csv(out / "top_terms.csv", index=False)

    pairs = []
    for a, b in itertools.combinations(primary, 2):
        for result in paired(test.Y, primary[a], primary[b], W, S):
            pairs.append({"model_a": a, "model_b": b, **result})
    pairs = pd.DataFrame(pairs)
    pairs["p_holm"] = pairs.groupby("metric")["p_value"].transform(holm)
    pairs.to_csv(out / "pairwise_tests.csv", index=False)

    shared_rows = metrics[metrics["thresholds"].isin(["shared", "constant"])]
    plots.model_intervals(shared_rows, len(test), out / "models.png")
    plots.emotion_f1(per_emo[per_emo["thresholds"] == "shared"], list(grid), emotions, out / "per_emotion_f1.png")
    if args.learning_curve:
        curve = learning_curve(train, val, test, chosen, features, factories, evaluate, args.seed)
        curve.to_csv(out / "learning_curve.csv", index=False)
        plots.learning_curves(curve, list(grid), out / "learning_curve.png")

    run_record = {
        # Relative path, so the record carries no personal folder names.
        "args": {**vars(args), "team_repo": os.path.relpath(args.team_repo)},
        "emotions": emotions,
        "documents": {name: len(part) for name, part in splits.items()},
        "fitting": "every model (and its vectoriser) fitted on train only; never refitted on train+validation",
        "selection": "feature set and setting with the best validation Jaccard under a shared threshold",
        "thresholds": RULES,
        "constant_label_set": constant_names,
        "constant_val_jaccard": constant_val,
        "test_use": "scored once per final model per threshold rule; the learning curve also scores test "
                    "at each training size, but nothing is chosen from test",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "run.json").write_text(json.dumps(run_record, indent=2, default=str) + "\n")

    shown = metrics[["model", "thresholds", "features", "params", "jaccard", "jaccard_low", "jaccard_high",
                     "micro_f1", "macro_f1"]]
    print("\n" + shown.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep=""))
    edge = sorted(set(metrics.loc[metrics["grid_edge"].eq(True), "model"]))
    if edge:
        print(f"\nnote: {', '.join(edge)} chose the smallest or largest value tried; widen --alphas or --cs")
    print(f"\nwrote {out}/ in {run_record['seconds']:.0f}s")
    return metrics


if __name__ == "__main__":
    main()
