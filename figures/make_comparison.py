"""Draws figures/model_comparison.png from the test results in the README.

To add the BiLSTM, fill in BILSTM below and run:  python figures/make_comparison.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Charles: replace None with (Jaccard, micro F1, macro F1) for the final BiLSTM.
BILSTM = None

MODELS = [
    ("SVM on word unigrams\n(official baseline)", (0.438, 0.572, 0.482)),
    ("SVM, tuned\nthresholds (capped)", (0.478, 0.601, 0.459)),
    ("TF-IDF\ncombined model", (0.565, 0.666, 0.507)),
    ("BiLSTM", BILSTM),
    ("Fine-tuned\nRoBERTa", (0.604, 0.720, 0.579)),
]
METRICS = ["Jaccard (main metric)", "Micro F1", "Macro F1"]
COLORS = ["#2a6fdb", "#9bbcf0", "#f28e2b"]

fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
x = np.arange(len(MODELS))
w = 0.26
for i, (metric, color) in enumerate(zip(METRICS, COLORS)):
    for j, (_, scores) in enumerate(MODELS):
        if scores is None:
            continue
        bar = ax.bar(x[j] + (i - 1) * w, scores[i], w, color=color,
                     edgecolor="white", linewidth=0.8, label=metric if j == 0 else None)
        ax.bar_label(bar, fmt="%.3f", fontsize=7.5, padding=2, color="#333")
for j, (_, scores) in enumerate(MODELS):
    if scores is None:
        ax.bar(x[j], 0.55, 3 * w, color="none", edgecolor="#aaa", hatch="//", linestyle="--")
        ax.text(x[j], 0.58, "results\npending", ha="center", fontsize=9, color="#777")

ax.set_xticks(x, [m for m, _ in MODELS], fontsize=9)
ax.set_ylim(0, 0.8)
ax.set_ylabel("Test score (3,259 tweets)")
ax.set_title("From unigrams to transformers: test results on SemEval-2018 E-c",
             fontsize=12, loc="left", pad=12)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.yaxis.grid(True, color="#e6e6e6")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("model_comparison.png"))
