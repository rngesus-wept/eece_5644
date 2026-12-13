# TF-IDF baselines for SemEval-2018 E-c (multi-label emotions)

EECE 5644 emotion detection project, TF-IDF part. Linear SVMs are not here
(a teammate owns them). Data, splits, emotion order and metrics all come from
the team module `semeval_data.py`, so the numbers line up with the other models.

## Setup

```bash
cd tfidf_multilabel
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The data is built once by the team script at the top of the repo, in a folder
git ignores. Never copy it into this folder or commit it (terms of use: do not
redistribute).

```bash
cd .. && python prepare_data.py
```

## Run

```bash
python -m tfidf_multilabel.run --learning-curve --out results/semeval_ec
```

Run it from this folder. `--team-repo` defaults to `$EECE5644_TEAM_REPO`, else
the repo folder above this one. Useful options: `--alphas 0.001,0.01,0.1` and `--cs 0.1,1,10` (the grids),
`--no-char`, `--bootstrap 2000`, `--jobs -1`.

The combined model is a second command, run after the first because it compares
itself with the saved predictions:

```bash
python -m tfidf_multilabel.combined                # validation only, test split dropped
python -m tfidf_multilabel.combined --score-test   # the final run, about 30 s
```

## What it does

- **Fitting:** every model and its vectoriser are fitted on train only, and
  never refitted on train + validation.
- **Choosing:** feature set, setting and thresholds are chosen on validation.
  The test set is scored once per final model per threshold rule. It is never
  used to choose anything.
- **Feature sets:**
  - `counts-1gram`: raw word counts.
  - `tfidf-1gram`: TF-IDF words. It uses the same vocabulary as
    `counts-1gram`, so the gap between the two is the weighting alone.
  - `tfidf-1+2gram`: TF-IDF words and word pairs.
  - `tfidf-1+2gram+char`: words and word pairs plus character 2-5 grams.
  - Settings shared by all four: lower case, min_df 2. TF-IDF is
    `(1 + log tf) * idf` with L2 normalisation.
- **Models:** each emotion is its own binary problem (one-vs-rest), and the
  setting is shared by all 11.
  - Multinomial NB and Bernoulli NB (alpha grid).
  - Logistic regression with balanced class weights (C grid).
  - Emotion centroids: cosine similarity to the mean tweet of each emotion.
- **Thresholds:** a tweet gets every emotion whose score clears the threshold.
  Predicting no emotion (neutral) is allowed.
  - Primary: one shared threshold, the one with the best validation Jaccard.
  - Secondary: one threshold per emotion, each with the best validation F1
    for that emotion.
  - Both searches try every distinct cut point.
- **Baseline:** the single label set with the best validation Jaccard, out of
  all 2^11, predicted for every tweet.
- **Metrics:** Jaccard (primary), micro F1 and macro F1, from
  `semeval_data.evaluate()`.
  - 95% bootstrap intervals over test tweets.
  - Paired tests between models: the bootstrap interval of the difference,
    and a permutation test that swaps each tweet's two predictions at random,
    with Holm correction.
  - Both are computed from per-tweet pieces and give exactly the numbers
    `evaluate()` gives, including tweets with no gold and no predicted
    emotions (counted as Jaccard 1). The tests check this.
- **Complement NB:** dropped from the grid. With two classes its log-odds are
  multinomial NB's minus a constant per emotion, so it ranks tweets the same
  way. `nb_equivalence.csv` checks this on validation.

## The combined model (`combined.py`)

1. **Features:** TF-IDF on words and word pairs from a tweet-aware tokeniser,
   plus character 2-5 grams (100,324 terms). The tokeniser keeps emoji,
   hashtags and runs of `!` and `?`, shortens stretched words and marks up to
   three words after a negation.
2. **First stage:** four models per emotion. Logistic regression (C = 3),
   logistic regression on naive Bayes log-count-ratio features (C = 1),
   multinomial NB (alpha = 0.1) and Bernoulli NB (alpha = 0.3).
3. **Second stage:** one logistic regression per emotion (C = 0.1) that reads
   all 44 first-stage scores. It is fitted on 5-fold out-of-fold scores.
4. **Decision:** no threshold. Out of all 2^11 label sets, it picks the one with
   the highest expected Jaccard, giving sets that are common in train a little
   more weight.

It was designed after the single models had been scored on test. Only validation
scores and cross-validation inside train were used to compare versions (well
over 100 were tried), and the settings were fixed before its one test run.

| Step (validation) | Jaccard |
|---|---|
| Best single model above | 0.515 |
| Best single model with the new tokeniser and log-count ratios | 0.541 |
| Average of the four models | 0.553 |
| Second stage, threshold picked on validation | 0.571 |
| Second stage, threshold picked by cross-validation inside train | 0.563 |
| Second stage, best expected Jaccard set (**final**) | 0.576 |

## Output (`results/semeval_ec/`)

| File | Contents |
|---|---|
| `data_checks.json` | rows, neutral tweets, emotion shares, empty text, duplicates within and across splits |
| `tokenization.csv` | whether `#` and emoji survive in each feature set |
| `nb_equivalence.csv` | multinomial vs complement NB on validation |
| `selection.csv` | every feature set x setting: validation scores under both threshold rules |
| `weighting.csv` | best validation Jaccard per model and feature set (counts vs TF-IDF) |
| `test_metrics.csv` | test scores with 95% intervals, validation scores, `grid_edge`, timings |
| `per_emotion.csv` | test precision, recall, F1, support per emotion, model and threshold rule |
| `thresholds.csv` | the chosen thresholds |
| `pairwise_tests.csv` | paired differences, intervals, permutation p and Holm-adjusted p |
| `predictions_test.csv` | tweet `ID` plus one 0/1 column per model and emotion; no text and no gold labels |
| `top_terms.csv` | the terms that point most strongly to each emotion |
| `learning_curve.csv` | test scores on nested subsets of train; threshold re-tuned on validation at each size |
| `models.png`, `per_emotion_f1.png`, `learning_curve.png` | figures |
| `run.json` | arguments, rules followed, versions, run time |
| `combined_test_metrics.csv`, `combined_per_emotion.csv` | the same scores for the combined model |
| `combined_pairwise_tests.csv` | combined model against each single model, Holm-adjusted over those four |
| `combined_predictions_test.csv` | tweet `ID` plus `combined_model__<emotion>` columns |
| `combined_models.png`, `combined_per_emotion_f1.png` | figures with all models |

Prediction columns are named `<model>__<emotion>` (shared threshold),
`<model>_per_emotion_thr__<emotion>` and `constant__<emotion>`. Join on `ID`
to line them up with other models.

## Results on SemEval-2018 E-c (English)

Train 6,838, validation 886, test 3,259 tweets. Fitted on train only, chosen
on validation, test scored once per model per threshold rule. 95% bootstrap
intervals over test tweets (2,000 resamples). Run time 35 s.

Combined model, and the single models with a shared threshold (primary):

| Model | Features | Setting | Jaccard | Micro F1 | Macro F1 |
|---|---|---|---|---|---|
| **Combined model** | tweet words 1+2gram+char | see above | 0.565 (0.554 to 0.576) | 0.666 (0.656 to 0.675) | 0.507 (0.496 to 0.518) |
| Multinomial NB | tfidf-1+2gram+char | alpha = 0.1 | 0.509 (0.500 to 0.519) | 0.628 (0.619 to 0.637) | 0.453 (0.442 to 0.463) |
| Logistic regression | tfidf-1+2gram+char | C = 1 | 0.501 (0.490 to 0.510) | 0.628 (0.618 to 0.637) | 0.519 (0.508 to 0.530) |
| Bernoulli NB | tfidf-1+2gram+char | alpha = 0.3 | 0.498 (0.489 to 0.507) | 0.624 (0.616 to 0.633) | 0.496 (0.486 to 0.507) |
| Constant: anger, disgust, joy, optimism, sadness | | | 0.320 (0.315 to 0.326) | 0.476 (0.469 to 0.482) | 0.236 (0.233 to 0.239) |
| Nearest centroid | tfidf-1+2gram | | 0.230 (0.223 to 0.236) | 0.372 (0.367 to 0.377) | 0.345 (0.340 to 0.350) |

The combined model beats every single model on Jaccard and micro F1 (Holm-adjusted
p = 0.002). Its Jaccard lead over multinomial NB is 0.056 (0.047 to 0.064). On
macro F1 it is 0.012 below logistic regression, which is not significant after
correction (p = 0.08). It rarely predicts trust (15 test tweets, F1 0.04) or
surprise (26 tweets, F1 0.14).

Per-emotion thresholds (secondary) lower Jaccard for every model except the
centroids, and raise macro F1 for the two NB models. See `test_metrics.csv`.
No chosen setting is at the edge of its grid, and every logistic regression
converged.

## Tests

```bash
pytest
```

36 tests. They check that:
- the metrics, every bootstrap draw and every permutation swap equal
  `semeval_data.evaluate()`, including empty gold and empty predictions;
- the threshold searches find the true best cut (checked by brute force);
- the constant baseline is the best label set;
- multinomial and complement NB differ only by a constant per emotion;
- the combined model's label set is the best one (checked by brute force), and
  it never reads the test split without `--score-test`;
- a full run's files agree with each other.

The tests that need the team repo or its data are skipped if it is not found.

## Paper section

`tfidf.tex` is the write-up (`\input{tfidf_multilabel/tfidf}` in `main.tex`).
Its three references are in `tfidf_refs.bib`.

## Limits

- Bootstrap intervals cover sampling of test tweets only, not the variation
  from a different training set.
- No stemming or stop-word list. The word tokeniser drops `#` and emoji (see
  `tokenization.csv`); only the character n-gram set keeps them.
- The learning curve scores the test set at each training size. It is
  descriptive only; nothing is chosen from it.
