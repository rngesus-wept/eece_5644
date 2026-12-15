import numpy as np
from conftest import EMOTIONS, make_splits, real_team

from tfidf_multilabel import data
from tfidf_multilabel.features import feature_sets, tokenisation_report


def test_checks_find_duplicates_empty_text_and_overlap():
    splits = make_splits()
    tr, te = splits["train"], splits["test"]
    tr.text[1] = "  "
    tr.text[2] = tr.text[3].upper() + "  http://x.co/1"
    tr.text[3] = tr.text[3] + " http://x.co/2"
    te.text[0] = tr.text[5]
    te.ids[1] = tr.ids[6]
    report = data.check(splits, EMOTIONS)
    assert report["rows"] == {"train": 330, "validation": 110, "test": 120}
    assert report["missing_or_empty_text"]["train"] == 1
    assert report["duplicate_text_within"]["train"] == 0
    assert report["duplicate_text_within_normalised"]["train"] == 1
    assert report["overlap_across_splits"]["train/test"] == {"same_id": 1, "same_text": 1, "same_text_normalised": 1}
    assert report["neutral"]["train"] == int((tr.Y.sum(1) == 0).sum())


def test_normalise():
    assert data.normalise("Hi  @Bob see https://t.co/x  NOW") == "hi @user see http now"


def test_tokenisation_report_sees_hashtags_and_emoji():
    splits = make_splits()
    fitted = {n: v.fit(splits["train"].text) for n, v in feature_sets().items()}
    report = tokenisation_report(fitted, splits["train"].text).set_index("features")
    assert (report.loc[["counts-1gram", "tfidf-1gram", "tfidf-1+2gram"], "terms_containing_#"] == 0).all()
    assert (report.loc[["counts-1gram", "tfidf-1gram", "tfidf-1+2gram"], "terms_containing_emoji"] == 0).all()
    assert report.loc["tfidf-1+2gram+char", "terms_containing_#"] > 0
    assert report.loc["tfidf-1+2gram+char", "terms_containing_emoji"] > 0


def test_team_splits_load_with_ids():
    team = real_team()
    try:
        splits = data.load_team_splits(team)
    except FileNotFoundError:
        import pytest
        pytest.skip("team data not prepared")
    assert {k: len(v) for k, v in splits.items()} == {"train": 6838, "validation": 886, "test": 3259}
    assert all(v.Y.shape[1] == 11 and set(np.unique(v.Y)) <= {0, 1} for v in splits.values())
