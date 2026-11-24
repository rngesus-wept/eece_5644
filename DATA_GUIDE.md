# Data Guide: SemEval-2018 Task 1, E-c (English)

How to get the data and feed it to every model in the proposal (`main.tex`):
SVM / TF-IDF baselines, BiLSTM, BERT / RoBERTa / Twitter-RoBERTa / SpanEmo, and
few-shot LLMs.

## 1. The task

Multi-label emotion classification. Each tweet is labelled with **zero or more**
of 11 emotions. Zero emotions means "neutral".

```
anger, anticipation, disgust, fear, joy, love,
optimism, pessimism, sadness, surprise, trust
```

This order is fixed. Column `j` of every label matrix is `EMOTIONS[j]` from
`semeval_data.py`. Always use that list rather than retyping it.

## 2. Get the data (once per computer)

The dataset's terms of use say **"Do not redistribute the data."** The data is
therefore **not in git**: no `.txt`, `.zip` or `.arrow` files. This also keeps
the repo safe to make public later. Each person rebuilds it locally:

```bash
pip install "datasets>=3" scikit-learn pandas numpy
python prepare_data.py
```

This downloads the official zip (~6 MB) and writes
`semeval2018_task1/subtask5.english/` (`train/`, `validation/`, `test/` `.arrow`
files).

**Everyone gets the same split.** The splits are the official SemEval
train / dev / test-gold files, not a random split, so there is no seed involved.
`prepare_data.py` also checks the SHA-256 of each official file and the row
counts. If anything differs by even one byte it stops with an error instead of
writing data.

If the download link is dead, get `SemEval2018-Task1-all-data.zip` from
<https://competitions.codalab.org/competitions/17751> or from a teammate
(privately, not via the repo), then run:

```bash
python prepare_data.py --zip /path/to/SemEval2018-Task1-all-data.zip
```

On Colab or another folder layout, point the code at the data with
`export SEMEVAL_DATA_DIR=/path/to/subtask5.english`.

## 3. Rows per split (English E-c)

| Split      | Rows       | Neutral (no emotion) | Avg. emotions per tweet | Use                     |
|------------|-----------:|---------------------:|------------------------:|-------------------------|
| train      | 6,838      | 204                  | 2.35                    | fit the models          |
| validation | 886        | 14                   | 2.44                    | pick settings           |
| test       | 3,259      | 75                   | 2.41                    | final score, run once   |
| **total**  | **10,983** |                      |                         |                         |

The labels are unbalanced. In train, disgust, anger and joy each appear in
36–38% of tweets, while surprise and trust appear in only about 5% each. That's
why the TF-IDF script uses `class_weight="balanced"`, and why macro-F1 is worth
reporting next to Jaccard.

| Emotion      | Train tweets | Share |
|--------------|-------------:|------:|
| disgust      | 2,602        | 38.1% |
| anger        | 2,544        | 37.2% |
| joy          | 2,477        | 36.2% |
| sadness      | 2,008        | 29.4% |
| optimism     | 1,984        | 29.0% |
| fear         | 1,242        | 18.2% |
| anticipation | 978          | 14.3% |
| pessimism    | 795          | 11.6% |
| love         | 700          | 10.2% |
| surprise     | 361          | 5.3%  |
| trust        | 357          | 5.2%  |

## 4. Rules so results are comparable

1. **Train on `train` only.** Fit vectorizers, vocabularies and models on it.
2. **Tune on `validation`.** Hyperparameters, epochs, decision threshold,
   prompt wording and choice of few-shot examples.
3. **Score on `test` once per final model.** Never tune on it.
4. **Report all three metrics** from `semeval_data.evaluate()`:
   - **Jaccard** (the official SemEval metric): per tweet,
     |gold ∩ predicted| / |gold ∪ predicted|, averaged.
   - **micro-F1**: dominated by the frequent emotions.
   - **macro-F1**: the average over emotions, so it shows how well rare
     emotions (surprise, trust) are handled.
5. Predictions are always an `(n_tweets, 11)` 0/1 matrix in `EMOTIONS` order.

## 5. Loading the data

`semeval_data.py` gives every model the same entry point:

```python
from semeval_data import EMOTIONS, load_splits, load_dataset_dict, evaluate

splits = load_splits()                 # plain Python / NumPy
train_texts, Y_train = splits["train"] # list[str], int array (6838, 11)
val_texts,   Y_val   = splits["validation"]
test_texts,  Y_test  = splits["test"]

ds = load_dataset_dict()               # Hugging Face DatasetDict (for transformers)
ds["train"][0]
# {'ID': '2017-En-21441', 'Tweet': '“Worry is a down payment ...',
#  'anger': False, 'anticipation': True, ..., 'trust': True}

df = ds["train"].to_pandas()           # pandas, if you prefer
```

| Model family              | Input                 | Labels                      | Load with                  |
|---------------------------|-----------------------|-----------------------------|----------------------------|
| SVM / TF-IDF + LR / SVC   | raw text → TF-IDF     | `Y` (n, 11) int             | `load_splits()`            |
| BiLSTM                    | token ids (padded)    | `Y` as float tensor         | `load_splits()`            |
| BERT / RoBERTa / TimeLM   | tokenizer output      | list of 11 floats per tweet | `load_dataset_dict()`      |
| SpanEmo (official code)   | original TSV files    | TSV columns                 | export, §6.4               |
| Few-shot LLM              | prompt text           | JSON list of emotion names  | `load_splits()`            |

## 6. What is in git and what is not

| Commit to git                              | Keep local only (in `.gitignore`)          |
|--------------------------------------------|--------------------------------------------|
| `prepare_data.py` (rebuilds the data)      | `semeval2018_task1/` (`.arrow`, zip, cache)  |
| `semeval_data.py` (loader + metrics)       | `SemEval2018-Task1-all-data/` (raw `.txt`) |
| `tfidf_baseline.py` and other model code   | `spanemo_data/`, `out/` (checkpoints)      |
| `DATA_GUIDE.md`, `main.tex`, ...           | `.DS_Store`, `__pycache__/`                |

Cite the dataset in the paper (`mohammad2018semeval` is already in `biblio.tex`),
as its terms of use require.
