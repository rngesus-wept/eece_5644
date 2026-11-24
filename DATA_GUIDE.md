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

## 6. Per-model recipes

### 6.1 SVM on unigrams (official baseline) and TF-IDF + LR / LinearSVC

Already implemented in [`tfidf_baseline.py`](tfidf_baseline.py):

```bash
python tfidf_baseline.py
```

The core of it:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                      token_pattern=r"(?u)[#@]?\w[\w']*")   # keeps #hashtags, @mentions
X_train = vec.fit_transform(train_texts)                     # fit on train only
X_val, X_test = vec.transform(val_texts), vec.transform(test_texts)

model = OneVsRestClassifier(LogisticRegression(C=3.0, class_weight="balanced", max_iter=2000))
model.fit(X_train, Y_train)            # one binary classifier per emotion
print(evaluate(Y_test, model.predict(X_test)))
```

Current results (C picked on validation):

| Model                         | Test Jaccard | Micro-F1 | Macro-F1 |
|-------------------------------|-------------:|---------:|---------:|
| SVM, unigrams (baseline)      | 0.435        | 0.569    | 0.481    |
| LinearSVC, uni+bigram TF-IDF  | 0.435        | 0.565    | 0.454    |
| LogReg, uni+bigram TF-IDF     | 0.435        | 0.565    | 0.454    |

### 6.2 BiLSTM (PyTorch)

One sigmoid output per emotion, trained with `BCEWithLogitsLoss`.

```python
import re
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from semeval_data import EMOTIONS, evaluate, load_splits

splits = load_splits()
tokenize = lambda t: re.findall(r"[#@]?\w[\w']*|[^\w\s]", t.lower())

# Vocabulary from train only. 0 = padding, 1 = unknown word.
counts = Counter(w for t in splits["train"][0] for w in tokenize(t))
vocab = {w: i + 2 for i, w in enumerate(w for w, c in counts.most_common() if c >= 2)}

MAX_LEN = 50
def encode(texts):
    X = torch.zeros(len(texts), MAX_LEN, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in tokenize(t)][:MAX_LEN]
        X[i, :len(ids)] = torch.tensor(ids)
    return X

loaders = {
    name: DataLoader(TensorDataset(encode(texts), torch.tensor(Y, dtype=torch.float32)),
                     batch_size=32, shuffle=(name == "train"))
    for name, (texts, Y) in splits.items()
}

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=200, hidden=128, n_labels=len(EMOTIONS)):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(2 * hidden, n_labels)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        h = h.masked_fill((x == 0).unsqueeze(-1), -1e9).max(dim=1).values  # max-pool real tokens
        return self.out(self.drop(h))                                       # logits

model = BiLSTM(len(vocab) + 2)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()

def predict(loader, threshold=0.5):
    model.eval()
    probs, gold = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(torch.sigmoid(model(x)))
            gold.append(y)
    return torch.cat(gold).int().numpy(), (torch.cat(probs) >= threshold).int().numpy()

for epoch in range(10):
    model.train()
    for x, y in loaders["train"]:
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    print(epoch, evaluate(*predict(loaders["validation"])))   # pick best epoch here

print("test", evaluate(*predict(loaders["test"])))
```

Ideas to improve it: pretrained GloVe Twitter embeddings for `self.emb`,
`pos_weight` in `BCEWithLogitsLoss` for the rare emotions, and tuning the
threshold on validation.

### 6.3 BERT-base, RoBERTa-base, Twitter-RoBERTa (TimeLM)

Hugging Face `Trainer` with `problem_type="multi_label_classification"`, which
uses a sigmoid + BCE loss. Labels must be **floats**.

```bash
pip install "transformers>=4.46" accelerate torch
```

```python
import numpy as np
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

from semeval_data import EMOTIONS, evaluate, load_dataset_dict

MODEL = "roberta-base"   # or "bert-base-uncased", "cardiffnlp/twitter-roberta-base-2022-154m"

ds = load_dataset_dict()
tok = AutoTokenizer.from_pretrained(MODEL)

def prep(batch):
    enc = tok(batch["Tweet"], truncation=True, max_length=128)
    enc["labels"] = [[float(batch[e][i]) for e in EMOTIONS] for i in range(len(batch["Tweet"]))]
    return enc

ds = ds.map(prep, batched=True, remove_columns=ds["train"].column_names)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL,
    num_labels=len(EMOTIONS),
    problem_type="multi_label_classification",
    id2label=dict(enumerate(EMOTIONS)),
    label2id={e: i for i, e in enumerate(EMOTIONS)},
)

def compute_metrics(p):
    probs = 1 / (1 + np.exp(-p.predictions))
    return evaluate(p.label_ids, probs >= 0.5)

args = TrainingArguments(
    output_dir=f"out/{MODEL.split('/')[-1]}",
    eval_strategy="epoch", save_strategy="epoch",
    learning_rate=2e-5, per_device_train_batch_size=16, num_train_epochs=4,
    weight_decay=0.01, load_best_model_at_end=True, metric_for_best_model="jaccard",
    report_to="none",
)
trainer = Trainer(model=model, args=args, train_dataset=ds["train"],
                  eval_dataset=ds["validation"], processing_class=tok,
                  compute_metrics=compute_metrics)
trainer.train()
print(trainer.evaluate(ds["test"], metric_key_prefix="test"))
```

Notes:
- For **Twitter-RoBERTa**, replace user mentions with `@user` and links with
  `http` first, which is how it was pretrained:
  `re.sub(r"@\w+", "@user", t)` and `re.sub(r"http\S+", "http", t)`.
- On older `transformers` (< 4.46) use `tokenizer=tok` instead of
  `processing_class=tok`, and `evaluation_strategy` instead of `eval_strategy`.
- A GPU (Colab T4 or better) makes 4 epochs take minutes instead of hours.

### 6.4 SpanEmo

SpanEmo is BERT-base plus the emotion names in the input plus a
label-correlation loss. Its official code (`github.com/hasanhuz/SpanEmo`) reads
the **original SemEval TSV files**. Export them from the `.arrow` data so it
uses exactly our splits:

```python
import os
from semeval_data import EMOTIONS, load_dataset_dict

ds = load_dataset_dict()
os.makedirs("spanemo_data", exist_ok=True)
for split, suffix in {"train": "train", "validation": "dev", "test": "test-gold"}.items():
    # newline="\r\n": the official files use Windows line endings.
    with open(f"spanemo_data/2018-E-c-En-{suffix}.txt", "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\t".join(["ID", "Tweet", *EMOTIONS]) + "\n")
        for row in ds[split]:
            f.write("\t".join([row["ID"], row["Tweet"], *(str(int(row[e])) for e in EMOTIONS)]) + "\n")
```

These files are byte-for-byte identical to the official ones. Like all data,
keep `spanemo_data/` out of git. Then follow the SpanEmo README for training,
and score its predictions with `semeval_data.evaluate()` so the numbers match
the other models.

### 6.5 Few-shot LLMs (Qwen, Llama, Flan-T5-XXL, Gemini)

No training: pick 2–10 examples from **train**, put them in the prompt, and ask
for JSON. Tune the prompt and examples on **validation**, then run **test** once.

```python
import json
import random
import re

from semeval_data import EMOTIONS, evaluate, labels_to_names, load_splits, names_to_labels

splits = load_splits()
train_texts, Y_train = splits["train"]

K = 5
shots = random.Random(0).sample(range(len(train_texts)), K)   # fixed seed = same shots for everyone

SYSTEM = (
    "You label the emotions of the person who wrote a tweet. Choose zero or more of: "
    + ", ".join(EMOTIONS)
    + '. Reply with JSON only, like {"emotions": ["joy", "optimism"]}. '
    "Use an empty list if no emotion applies."
)

def build_messages(tweet):
    msgs = [{"role": "system", "content": SYSTEM}]
    for i in shots:
        gold = [e for e, on in zip(EMOTIONS, Y_train[i]) if on]
        msgs += [{"role": "user", "content": train_texts[i]},
                 {"role": "assistant", "content": json.dumps({"emotions": gold})}]
    msgs.append({"role": "user", "content": tweet})
    return msgs

def parse(reply):
    """LLM text -> 0/1 row. Unparseable replies count as neutral."""
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        return names_to_labels(json.loads(match.group(0))["emotions"])
    except (AttributeError, ValueError, KeyError, TypeError):
        return [0] * len(EMOTIONS)

def call_llm(messages):
    raise NotImplementedError("plug in a model, see below")

val_texts, Y_val = splits["validation"]
preds = [parse(call_llm(build_messages(t))) for t in val_texts]
print(evaluate(Y_val, preds))
```

Plugging in a model for `call_llm`:

```python
# Open-weight chat models (Qwen, Llama) with transformers. A GPU is needed for 7-8B.
from transformers import pipeline
pipe = pipeline("text-generation", model="Qwen/Qwen2.5-7B-Instruct")   # or "meta-llama/Llama-3.1-8B-Instruct"
call_llm = lambda m: pipe(m, max_new_tokens=60, do_sample=False)[0]["generated_text"][-1]["content"]

# Gemini (API key in GEMINI_API_KEY): pip install google-genai
from google import genai
client = genai.Client()
def call_llm(m):
    text = "\n\n".join(f"{x['role'].upper()}: {x['content']}" for x in m) + "\n\nASSISTANT:"
    return client.models.generate_content(model="gemini-2.5-flash", contents=text).text
```

Notes:
- **Flan-T5** is not a chat model. Flatten the messages into one prompt string,
  as in the Gemini example, and use `pipeline("text2text-generation", ...)`.
- Qwen, Llama and Flan-T5 are **open-weight**, so they can also be fine-tuned
  (e.g. LoRA on a small version) if time allows. Gemini is API-only.
- With 5 random shots, rare emotions (surprise, trust) may never appear in an
  example. Try choosing shots so that every emotion appears at least once.
- The test set has 3,259 tweets, so one test run means 3,259 calls. Iterate on
  validation (886), or on a fixed subset of it, to save time and API cost.

## 7. What is in git and what is not

| Commit to git                              | Keep local only (in `.gitignore`)          |
|--------------------------------------------|--------------------------------------------|
| `prepare_data.py` (rebuilds the data)      | `semeval2018_task1/` (`.arrow`, zip, cache)  |
| `semeval_data.py` (loader + metrics)       | `SemEval2018-Task1-all-data/` (raw `.txt`) |
| `tfidf_baseline.py` and other model code   | `spanemo_data/`, `out/` (checkpoints)      |
| `DATA_GUIDE.md`, `main.tex`, ...           | `.DS_Store`, `__pycache__/`                |

Cite the dataset in the paper (`mohammad2018semeval` is already in `biblio.tex`),
as its terms of use require.
