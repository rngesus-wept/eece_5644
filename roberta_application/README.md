# SemEval 2018 Task 1: Multi-Label Emotion Classification

This repository branch contains a RoBERTa-based system for detecting eleven emotions in English tweets from SemEval 2018 Task 1, Subtask E-c. It includes a checksum-verified data preparation pipeline, shared data-loading and evaluation utilities, and a notebook that trains a baseline, searches hyperparameters with Optuna, and compares the tuned model with the baseline.

## Task and labels

Given a tweet, the model predicts a set of applicable emotions. More than one emotion may be present in a tweet. The label set is **anger, anticipation, disgust, fear, joy, love, optimism, pessimism, sadness, surprise,** and **trust**. Tweets with no positive emotion labels are treated as neutral by the shared utilities.

## Code files

| File | Purpose |
|---|---|
| [`prepare_data.py`](../prepare_data.py) | Downloads or accepts the official SemEval archive, reads the requested language's E-c splits, verifies the source files with SHA-256 checksums, checks the English split sizes, and saves a Hugging Face `DatasetDict` to disk. English is the default language. |
| [`semeval_data.py`](../semeval_data.py) | Provides the canonical emotion order, a loader for the saved train/validation/test data, conversion between emotion names and multi-hot labels, and shared evaluation metrics: sample-averaged Jaccard, Micro F1, and Macro F1. `SEMEVAL_DATA_DIR` can override the default data directory. |
| [`roberta-base.ipynb`](roberta-base.ipynb) | End-to-end RoBERTa experiment: loads the data, tokenizes tweets, trains the baseline, calibrates its validation threshold, runs Optuna hyperparameter search, retrains the best configuration, evaluates on the test split, and creates aggregate and per-emotion comparison tables and graphs. |

## Methodology

1. **Prepare and verify the data.** The preparation script reads the English training, development, and test-gold files from the official archive. It validates their hashes and expected row counts before saving the splits.
2. **Build consistent model inputs.** The notebook maps tweets to RoBERTa tokens with a maximum sequence length of 128 and converts the eleven Boolean target columns into multi-hot labels.
3. **Train a baseline.** The baseline uses `roberta-base`, five epochs, a training batch size of 16, a learning rate of `2e-5`, and weight decay of `0.01`. It evaluates Jaccard, Micro F1, and Macro F1 on validation data at each epoch.
4. **Tune and select a model.** Optuna runs ten trials over learning rate, batch size, epoch count, weight decay, and warmup steps. The search objective is validation Jaccard at threshold 0.5. The best completed trial is retrained, and its global prediction threshold is selected on validation data. The search ranges and winning trial are listed below.
5. **Compare held-out results.** Both baseline and tuned predictions are evaluated on the test split. The notebook presents aggregate metrics and per-emotion test F1, with visual comparisons. Test labels are not used to select hyperparameters or thresholds.

## Training and evaluation flow

```mermaid
flowchart TD
    A[Official SemEval E-c archive] --> B[prepare_data.py: verify checksums and create splits]
    B --> C[semeval_data.py: load shared splits and label order]
    C --> D[Tokenize tweets and build multi-hot targets]
    D --> E[Train RoBERTa baseline]
    E --> F[Select baseline threshold on validation data]
    F --> G[Optuna: 10 trials, validation Jaccard at 0.5]
    G --> H{Trial is competitive?}
    H -->|No| I[Prune trial]
    I --> G
    H -->|Yes / completed| J[Select best completed configuration]
    J --> K[Retrain best configuration]
    K --> L[Select tuned threshold on validation data]
    L --> M[Evaluate both models on test data]
    M --> N[Compare overall metrics and per-emotion F1]
```

## Dataset

The notebook uses the English E-c split:

| Split | Tweets |
|---|---:|
| Train | 6,838 |
| Validation | 886 |
| Test | 3,259 |

The raw SemEval data is not tracked in this repository. The dataset terms prohibit redistribution, and the generated dataset and Arrow files are ignored by Git. Run `prepare_data.py` locally to download and prepare the data, or pass an existing official archive with `--zip`. The English data is also available through the [SemEval-2018 Task 1 competition page](https://competitions.codalab.org/competitions/17751); consult its terms before downloading or sharing it.

## Results

The following results are from the completed Kaggle notebook run. Baseline and tuned-model thresholds were chosen separately on validation data: **0.40** for the baseline and **0.35** for the tuned model. The table reports the resulting validation and test metrics.

PDF exports of the notebook's comparison tables and graphs are in [`results/`](results/):

| File | Contents |
|---|---|
| [`table1_overall_metrics.pdf`](results/table1_overall_metrics.pdf) | Overall Jaccard, Micro F1, and Macro F1 for baseline and tuned models on validation and test data |
| [`table2_per_emotion_test_f1.pdf`](results/table2_per_emotion_test_f1.pdf) | Per-emotion test F1, support, and change from baseline to tuned |
| [`graph1_overall_metrics.pdf`](results/graph1_overall_metrics.pdf) | Bar charts of overall validation and test metrics |
| [`graph2_test_f1_by_emotion.pdf`](results/graph2_test_f1_by_emotion.pdf) | Baseline and tuned test F1 for each emotion |
| [`graph3_test_f1_change_by_emotion.pdf`](results/graph3_test_f1_change_by_emotion.pdf) | Change in test F1 for each emotion (tuned minus baseline) |

| Metric | Baseline validation | Tuned validation | Baseline test | Tuned test | Test change |
|---|---:|---:|---:|---:|---:|
| Jaccard | 0.6102 | 0.6028 | 0.6039 | 0.6042 | +0.0003 |
| Micro F1 | 0.7222 | 0.7190 | 0.7189 | 0.7202 | +0.0013 |
| Macro F1 | 0.5439 | 0.5835 | 0.5457 | 0.5785 | +0.0329 |

The best Optuna trial achieved validation Jaccard **0.6068** at the search's fixed threshold of 0.5. Six of ten trials completed; four were pruned by Optuna. The final retrained model used a validation-selected threshold of 0.35, so its results are not the same quantity as the best trial's fixed-threshold objective.

| Hyperparameter | Search space | Best trial |
|---|---|---:|
| Learning rate | $10^{-5}$ to $5\times10^{-5}$, log scale | $4.9854\times10^{-5}$ |
| Training batch size | 16 or 32 | 32 |
| Epochs | 3 to 6 | 6 |
| Weight decay | 0 to 0.1 | 0.0800 |
| Warmup steps | 0 to 20% of estimated training steps | 112 |

### Test F1 by emotion

| Emotion | Positive support | Baseline F1 | Tuned F1 | Change |
|---|---:|---:|---:|---:|
| Anger | 1,101 | 0.794 | 0.790 | -0.004 |
| Anticipation | 425 | 0.235 | 0.317 | +0.082 |
| Disgust | 1,099 | 0.760 | 0.762 | +0.002 |
| Fear | 485 | 0.739 | 0.741 | +0.002 |
| Joy | 1,442 | 0.860 | 0.864 | +0.004 |
| Love | 516 | 0.664 | 0.654 | -0.009 |
| Optimism | 1,143 | 0.759 | 0.765 | +0.005 |
| Pessimism | 375 | 0.394 | 0.439 | +0.046 |
| Sadness | 960 | 0.724 | 0.714 | -0.010 |
| Surprise | 170 | 0.012 | 0.203 | +0.191 |
| Trust | 153 | 0.061 | 0.114 | +0.054 |

### Interpretation

- The tuned model improved test Macro F1 by **0.0329**, with especially large gains for surprise and anticipation.
- Test Jaccard increased by only **0.0003**, so tuning did not produce a meaningful improvement in the primary overall metric.
- Rare emotions remain challenging: surprise and trust have the smallest positive supports and the lowest tuned F1 scores. Anger, love, and sadness also had small test F1 decreases.
- The hyperparameter search was limited to ten trials and one seed. The selected configuration is the best found in this run, not a guarantee of the best possible settings.

## Running the project

Prepare the default English dataset from the official archive:

```bash
python prepare_data.py
```

To use an archive already downloaded:

```bash
python prepare_data.py --zip /path/to/SemEval2018-Task1-all-data.zip
```

Then open and run [`roberta-base.ipynb`](roberta-base.ipynb) in an environment with Python, PyTorch, Hugging Face Transformers and Datasets, NumPy, pandas, scikit-learn, and Matplotlib installed. The notebook was run on Kaggle; paths and available accelerators may need adjustment in another environment. For additional dataset and project setup details, see [`DATA_GUIDE.md`](../DATA_GUIDE.md).

## References

- Mohammad, S., Bravo-Marquez, F., Salameh, M., and Kiritchenko, S. (2018). [SemEval-2018 Task 1: Affect in Tweets](https://aclanthology.org/S18-1001/). *Proceedings of the 12th International Workshop on Semantic Evaluation*, 1–17.
- Liu, Y. et al. (2019). [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692).
- Hugging Face Transformers documentation: [Auto Classes](https://huggingface.co/docs/transformers/en/model_doc/auto), [Trainer](https://huggingface.co/docs/transformers/en/main_classes/trainer), and [hyperparameter search](https://huggingface.co/docs/transformers/en/hpo_train).
- Cardiff NLP. [`cardiffnlp/roberta-base-tweet-topic-multi-all` model card](https://huggingface.co/cardiffnlp/roberta-base-tweet-topic-multi-all) (related tweet-topic model; the notebook fine-tunes `roberta-base` for emotion classification).
- [Build a Text Classification Model in 5 Hours | Hugging Face from Scratch](https://www.youtube.com/watch?v=XNDY7jtihok) (video).
