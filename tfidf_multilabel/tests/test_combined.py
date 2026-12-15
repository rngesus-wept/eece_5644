import numpy as np
import pandas as pd
import pytest
from conftest import EMOTIONS, fake_team, make_splits, sklearn_evaluate

from tfidf_multilabel import combined, run


def test_tokeniser_keeps_tweet_signals():
    words = combined.tokenise("@sam I'm not happy about this sooooo #Sad 😬 !! https://t.co/x")
    assert "@user" in words and "@sam" not in words
    assert "#sad" in words and "sad" in words
    assert "soo" in words and "😬" in words and "!!" in words
    assert "not_happy" in words and "not_about" in words and "not_this" in words
    assert "not_soo" not in words
    assert not any("t.co" in w for w in words)


def test_best_set_matches_brute_force():
    rng = np.random.default_rng(0)
    k, Y = 4, (rng.random((200, 4)) < [0.5, 0.4, 0.2, 0.1]).astype(int)
    L = rng.normal(-0.5, 1.5, (30, k))
    got = combined.best_set(L, Y)
    sets = [tuple((i >> j) & 1 for j in range(k)) for i in range(2 ** k)]
    share = Y.mean(0)
    for row, chosen in zip(L, got):
        p = 1 / (1 + np.exp(-row))
        chance = []
        for s in sets:
            s = np.array(s)
            alone = np.prod(np.where(s, share, 1 - share))
            seen = (Y == s).all(1).mean()
            ratio = (seen + combined.PRIOR * alone) / ((1 + combined.PRIOR) * alone)
            chance.append(np.prod(np.where(s, p, 1 - p)) * ratio ** combined.GAMMA)

        def expected(a):
            return sum(c * (1.0 if not any(a) and not any(b) else
                            sum(x & y for x, y in zip(a, b)) / sum(x | y for x, y in zip(a, b)))
                       for c, b in zip(chance, sets))

        assert expected(tuple(chosen)) == pytest.approx(max(map(expected, sets)), rel=1e-9)


def test_best_set_can_predict_no_emotion():
    Y = np.vstack([np.eye(3, dtype=int), np.zeros((3, 3), dtype=int)])
    assert combined.best_set(np.full((1, 3), -8.0), Y).sum() == 0


def test_without_the_flag_the_test_split_is_never_used(tmp_path):
    splits = make_splits()
    splits["test"] = None  # would fail if anything read it
    scores, _ = combined.main(["--jobs", "1", "--out", str(tmp_path)], team=fake_team(), splits=splits)
    assert scores["jaccard"] > 0.7
    assert not list(tmp_path.iterdir())


def test_saved_files_agree_with_each_other(tmp_path):
    splits = make_splits()
    common = ["--jobs", "1", "--bootstrap", "200", "--out", str(tmp_path)]
    run.main([*common, "--alphas", "0.1,1", "--cs", "1,10"], team=fake_team(), splits=splits)
    combined.main([*common, "--score-test"], team=fake_team(), splits=splits)

    test = splits["test"]
    saved = pd.read_csv(tmp_path / "combined_predictions_test.csv")
    assert list(saved["ID"]) == list(test.ids)
    assert list(saved.columns) == ["ID"] + [f"combined_model__{e}" for e in EMOTIONS]
    got = sklearn_evaluate(test.Y, saved.drop(columns="ID").to_numpy())
    row = pd.read_csv(tmp_path / "combined_test_metrics.csv").iloc[0]
    for m in got:
        assert got[m] == pytest.approx(row[m], abs=1e-12)
        assert row[f"{m}_low"] <= row[m] <= row[f"{m}_high"]
    assert pd.read_csv(tmp_path / "combined_per_emotion.csv")["f1"].mean() == pytest.approx(got["macro_f1"])
    pairs = pd.read_csv(tmp_path / "combined_pairwise_tests.csv")
    assert len(pairs) == 4 * 3 and (pairs["p_holm"] >= pairs["p_value"]).all()
    for name in ("combined_models.png", "combined_per_emotion_f1.png"):
        assert (tmp_path / name).stat().st_size > 0
