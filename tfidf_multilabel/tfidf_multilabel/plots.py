import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#ffffff"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# Fixed order: a model keeps its colour in every figure.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def _style(ax, grid_axis=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=1)


def _titles(ax, title, subtitle, pad=0.0):
    ax.text(0, 1.14 + pad, title, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.06 + pad, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")


def _save(fig, path):
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


METRIC_LABELS = {"jaccard": "Jaccard (primary)", "micro_f1": "Micro F1", "macro_f1": "Macro F1"}


def model_intervals(table, n_test, path, title="Test scores by model (shared threshold)"):
    """One row per model, one panel per metric: the test score and its 95%
    bootstrap interval."""
    table = table.sort_values("jaccard").reset_index(drop=True)
    labels = [m if not f else f"{m}\n{f}" for m, f in zip(table["model"], table["features"].fillna(""))]
    rows = np.arange(len(table))
    fig, axes = plt.subplots(1, 3, figsize=(11, 1.4 + 0.62 * len(table)), sharey=True)
    for ax, metric in zip(axes, METRIC_LABELS):
        low, high, value = table[f"{metric}_low"], table[f"{metric}_high"], table[metric]
        ax.errorbar(value, rows, xerr=[value - low, high - value], fmt="none", ecolor=SERIES[0], elinewidth=1.5,
                    capsize=5, capthick=1.5)
        ax.plot(value, rows, "o", color=SERIES[0], markersize=5, zorder=3)
        span = max(high.max() - low.min(), 1e-6)
        for row, v, hi in zip(rows, value, high):
            ax.text(hi + 0.04 * span, row, f"{v:.3f}", va="center", fontsize=9, color=INK)
        ax.set_xlim(low.min() - 0.08 * span, high.max() + 0.28 * span)
        ax.set_xlabel(METRIC_LABELS[metric], fontsize=9, color=MUTED)
        _style(ax, "x")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(rows, labels)
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[0].set_ylim(-0.6, len(table) - 0.4)
    _titles(axes[0], title,
            f"Dot: estimate. Line: 95% bootstrap interval. {n_test:,} test tweets.",
            pad=0.25 / max(len(table), 1))
    _save(fig, path)


def emotion_f1(per_emotion, model_order, emotions, path, title="Test F1 per emotion (shared threshold)"):
    """Test F1 for each emotion (rows) and model (columns), labelled with values."""
    models = [m for m in model_order if m in set(per_emotion["model"])]
    grid = per_emotion.pivot(index="emotion", columns="model", values="f1").reindex(index=emotions, columns=models)
    support = per_emotion.drop_duplicates("emotion").set_index("emotion")["support"].reindex(emotions)
    fig, ax = plt.subplots(figsize=(1.5 * len(models) + 3.2, 0.45 * len(emotions) + 1.6))
    mesh = ax.pcolormesh(grid.to_numpy(), cmap=BLUES, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=2)
    ax.invert_yaxis()
    for i in range(len(emotions)):
        for j in range(len(models)):
            v = grid.iat[i, j]
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color=SURFACE if v > 0.55 else INK)
    ax.set_xticks(np.arange(len(models)) + 0.5, models)
    ax.set_yticks(np.arange(len(emotions)) + 0.5, [f"{e} ({support[e]:,})" for e in emotions])
    ax.tick_params(colors=INK, length=0, labelsize=9)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0, labelsize=8)
    bar.set_label("Test F1", fontsize=9, color=MUTED)
    ax.text(0, 1.16, title, transform=ax.transAxes, fontsize=12,
            fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.10, "In brackets: test tweets with that emotion.", transform=ax.transAxes, fontsize=9,
            color=MUTED, va="bottom")
    _save(fig, path)


def learning_curves(curve, model_order, path):
    """Test Jaccard against the number of training tweets, one line per model."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    sizes = np.sort(curve["n_train"].unique())
    for slot, model in enumerate(model_order):
        part = curve[curve["model"] == model].sort_values("n_train")
        if part.empty:
            continue
        ax.plot(part["n_train"], part["jaccard"], "-o", color=SERIES[slot], linewidth=2, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, solid_capstyle="round", label=model)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Training tweets (log scale)", fontsize=9, color=MUTED)
    ax.set_ylabel("Jaccard on the test set", fontsize=9, color=MUTED)
    _style(ax, "y")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    _titles(ax, "Learning curves",
            "Settings fixed from the full training set; the threshold is re-tuned on validation at each size.")
    _save(fig, path)
