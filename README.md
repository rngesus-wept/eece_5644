# From Unigrams to Transformers: Multi-Label Emotion Classification

EECE 5644 final project, Fall 2026. Margaret Lee, Avika Khemuka, Charles Tam and Yogesh Jethani.

We compare four families of models on the English part of SemEval-2018 Task 1, subtask E-c. Each tweet can have any number of 11 emotions (anger, anticipation, disgust, fear, joy, love, optimism, pessimism, sadness, surprise and trust), so this is a multi-label problem. Everyone used the same splits (6,838 training, 886 validation and 3,259 test tweets) and the same metrics: Jaccard, which is the official task metric, plus micro F1 and macro F1.

## Where the code is

Each part has its own folder with its code, results and section of the paper. Start with the README or report inside each folder.

| Part | Folder | Author | Branch with full history |
|---|---|---|---|
| SVM on word unigrams | [`svm_baseline/`](svm_baseline/) | Margaret Lee | `maggie-edits` |
| TF-IDF baselines | [`tfidf_multilabel/`](tfidf_multilabel/) | Avika Khemuka | `avika-tfidf-multilabel` |
| BiLSTM | [`bilstm/`](bilstm/) | Charles Tam | `charlest` |
| Fine-tuned RoBERTa | [`roberta_application/`](roberta_application/) | Yogesh Jethani | `Yogesh_edit_branch` |

Shared files at the top level:

* `prepare_data.py` and `semeval_data.py` download and load the data. See [`DATA_GUIDE.md`](DATA_GUIDE.md). The data itself is not in the repo.
* `main.tex`, `header.tex` and `biblio.tex` build the paper.

## Results

![Test results for each model](figures/model_comparison.png)

| Model | Jaccard | Micro F1 | Macro F1 |
|---|---|---|---|
| SVM on word unigrams (official baseline) | 0.438 | 0.572 | 0.482 |
| SVM, tuned thresholds (capped) | 0.478 | 0.601 | 0.459 |
| TF-IDF combined model | 0.565 | 0.666 | 0.507 |
| BiLSTM (two layers, tuned, no reweighting) | 0.563 | 0.676 | 0.522 |
| Fine-tuned RoBERTa (tuned) | **0.604** | **0.720** | **0.579** |

All scores are on the 3,259 test tweets. The chart is drawn by [`figures/make_comparison.py`](figures/make_comparison.py); to update it, fill in the numbers at the top of that file and run it.
