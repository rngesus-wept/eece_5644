import json

import numpy as np
import pandas as pd
import pytest
from conftest import EMOTIONS, fake_team, make_splits, sklearn_evaluate

from tfidf_multilabel import run

OUTPUTS = ["data_checks.json", "tokenization.csv", "nb_equivalence.csv", "selection.csv", "weighting.csv",
           "test_metrics.csv", "per_emotion.csv", "thresholds.csv", "top_terms.csv", "predictions_test.csv",
           "pairwise_tests.csv", "learning_curve.csv", "run.json", "models.png", "per_emotion_f1.png",
           "learning_curve.png"]
MODELS = ["Multinomial NB", "Bernoulli NB", "Nearest centroid", "Logistic regression"]


def test_end_to_end_outputs_agree_with_each_other(tmp_path):
    splits = make_splits()
    out = tmp_path / "out"
    metrics = run.main(["--learning-curve", "--bootstrap", "200", "--jobs", "1", "--alphas", "0.01,0.1,1",
                        "--cs", "1,10", "--out", str(out)], team=fake_team(), splits=splits)
    for name in OUTPUTS:
        assert (out / name).stat().st_size > 0, name

    assert list(metrics["model"]) == [run.CONSTANT] + [m for m in MODELS for _ in range(2)]
    assert list(metrics["thresholds"]) == ["constant"] + ["shared", "per-emotion"] * 4
    shared = metrics[metrics["thresholds"] == "shared"].set_index("model")
    assert (shared["jaccard"] > 0.7).all()
    assert (shared["jaccard"] > metrics.loc[0, "jaccard"]).all()
    for m in ("jaccard", "micro_f1", "macro_f1"):
        assert (metrics[f"{m}_low"] <= metrics[m]).all() and (metrics[m] <= metrics[f"{m}_high"]).all()

    # The predictions file has IDs and 0/1 columns only (no text), and reproduces the reported numbers.
    predictions = pd.read_csv(out / "predictions_test.csv")
    test = splits["test"]
    assert list(predictions["ID"]) == list(test.ids)
    assert set(np.unique(predictions.drop(columns="ID").to_numpy())) <= {0, 1}
    assert not any(predictions[c].astype(str).isin(test.text).any() for c in predictions.columns)
    for model in MODELS:
        for suffix, rule in (("", "shared"), ("_per_emotion_thr", "per-emotion")):
            cols = [f"{run.slug(model)}{suffix}__{e}" for e in EMOTIONS]
            got = sklearn_evaluate(test.Y, predictions[cols].to_numpy())
            row = metrics[(metrics["model"] == model) & (metrics["thresholds"] == rule)].iloc[0]
            for m in got:
                assert got[m] == pytest.approx(row[m], abs=1e-12)

    record = json.loads((out / "run.json").read_text())
    assert "train only" in record["fitting"]
    assert record["documents"] == {"train": 330, "validation": 110, "test": 120}
    selection = pd.read_csv(out / "selection.csv")
    assert set(selection["features"]) == {"counts-1gram", "tfidf-1gram", "tfidf-1+2gram", "tfidf-1+2gram+char"}
    nb = pd.read_csv(out / "nb_equivalence.csv")
    assert nb["same_predictions_per_emotion_thr"].all()

    # At full size the learning curve repeats the main (shared threshold) result.
    curve = pd.read_csv(out / "learning_curve.csv")
    assert curve["n_train"].max() == 330 and curve["n_train"].nunique() >= 2
    full = curve[curve["n_train"] == 330].set_index("model")["jaccard"]
    for model in MODELS:
        assert full[model] == pytest.approx(shared.loc[model, "jaccard"], abs=1e-12)

    pairs = pd.read_csv(out / "pairwise_tests.csv")
    assert len(pairs) == 6 * 3 and (pairs["p_holm"] >= pairs["p_value"]).all()
