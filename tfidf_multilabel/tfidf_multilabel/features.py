import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def feature_sets(min_df=2, max_features=None, char=True):
    """Named text representations, cheapest first.

    counts-1gram and tfidf-1gram share a vocabulary, so the gap between them is
    the effect of the weighting alone. The last set adds character 2-5 grams
    (within word boundaries) to the word 1+2 grams.
    """
    common = dict(lowercase=True, strip_accents="unicode", min_df=min_df, max_features=max_features)
    sets = {
        "counts-1gram": CountVectorizer(ngram_range=(1, 1), **common),
        "tfidf-1gram": TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True, **common),
        "tfidf-1+2gram": TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, **common),
    }
    if char:
        sets["tfidf-1+2gram+char"] = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, **common)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, **common)),
        ])
    return sets


HASHTAG = re.compile(r"#\w+")
# Emoji and pictographs, dingbats, flags; enough to tell whether they survive.
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF]")


def tokenisation_report(features, text):
    """For each fitted feature set: does '#' survive, does the hashtag word
    survive, and do emoji characters survive as features?"""
    text = list(text)
    tags = [t.lower() for doc in text for t in HASHTAG.findall(doc)]
    tag_words = {t[1:] for t in tags}
    emoji = [e for doc in text for e in EMOJI.findall(doc)]
    rows = []
    for name, vec in features.items():
        terms = pd.Series(vec.get_feature_names_out())
        terms = terms.str.replace(r"^(word|char)__", "", regex=True)
        with_hash = terms[terms.str.contains("#", regex=False)]
        with_emoji = terms[terms.str.contains(EMOJI)]
        word_terms = set(terms)
        rows.append({
            "features": name,
            "n_terms": len(terms),
            "train_tweets_with_hashtag": sum(bool(HASHTAG.search(d)) for d in text),
            "train_tweets_with_emoji": sum(bool(EMOJI.search(d)) for d in text),
            "terms_containing_#": len(with_hash),
            "hashtag_words_kept_as_terms": f"{len(tag_words & word_terms)}/{len(tag_words)}",
            "terms_containing_emoji": len(with_emoji),
            "distinct_emoji_in_train": len(set(emoji)),
            "example_#_terms": " | ".join(with_hash.head(5)),
            "example_emoji_terms": " | ".join(with_emoji.head(5)),
        })
    return pd.DataFrame(rows)
