"""Figures for the word-unigram SVM. Reads saved results; trains nothing.

Run from the repo root (paths below are relative to it):

    python margaret_svm_baseline/svm_unigram.py            # writes out/svm_unigram/metrics.json
    python margaret_svm_baseline/svm_kernel_comparison.py  # writes out/svm_kernel_comparison/...
    python margaret_svm_baseline/plot_svm.py               # writes PNGs + PDFs to out/plots/

The paper's PDFs are copies in margaret_svm_baseline/figures/svm/; recopy after replotting.

1. svm_c_sweep        validation curve: score vs C, chosen C marked
2. svm_per_emotion    test F1 per emotion, sorted by how common it is in train
3. svm_rbf_heatmap    RBF validation Jaccard over C x gamma, vs the linear SVM
4. svm_top_words      largest SVM weights for a few emotions
5. svm_threshold_metrics     test Jaccard / micro-F1 / macro-F1 per threshold variant
6. svm_threshold_per_emotion test F1 per emotion per threshold variant
7. svm_threshold_pred_rate   how often each emotion is predicted vs how often it occurs
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root

# Palette: fixed-order categorical slots + one-hue blue ramp for magnitude.
SERIES = ["#257de0", "#f47230", "#00b894"]           # blue, orange, aqua
BLUE_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
MUTED = "#c2c2c2"

METRICS = [("jaccard", "Jaccard (official)"), ("micro_f1", "micro-F1"), ("macro_f1", "macro-F1")]
TOP_WORD_EMOTIONS = ["joy", "surprise", "trust"]     # one strong, two weak emotions
VARIANTS = [("default", "Default (cutoff 0)"), ("jaccard", "Jaccard-tuned cutoffs"),
            ("capped", "Jaccard-tuned, capped")]     # fixed order = fixed colors


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  {out}/{name}.png")


def plot_c_sweep(m, out):
    sweep = m["c_sweep_validation"]
    Cs = [s["C"] for s in sweep]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (key, label), color in zip(METRICS, SERIES):
        ys = [s[key] for s in sweep]
        ax.plot(Cs, ys, color=color, lw=2, marker="o", ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        best = int(np.argmax(ys))
        ax.annotate(f"{ys[best]:.3f}", (Cs[best], ys[best]), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=INK, fontsize=8.5)
    ax.axvline(m["C"], color=INK_2, lw=1, ls="--", zorder=0)
    ax.text(m["C"], 0.02, f" C = {m['C']:g}", transform=ax.get_xaxis_transform(),
            color=INK_2, fontsize=9, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(Cs)
    ax.set_xticklabels([f"{c:g}" for c in Cs])
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("C (inverse regularization strength, log scale)")
    ax.set_ylabel("Validation score")
    ax.set_title("Validation scores across C", pad=16)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.32), labelcolor=INK_2)
    ax.set_xlim(Cs[0] * 0.7, Cs[-1] * 1.4)
    save(fig, out, "svm_c_sweep")


def plot_per_emotion(m, out):
    pe = m["per_emotion_test"]
    emos = sorted(pe, key=lambda e: pe[e]["train_share"])      # rarest at the bottom
    f1 = [pe[e]["f1"] for e in emos]
    labels = [f"{e}  ({pe[e]['train_share']:.0%})" for e in emos]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(labels, f1, height=0.62, color=SERIES[0], edgecolor="white", linewidth=2)
    for y, v in enumerate(f1):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", color=INK, fontsize=9)
    macro = m["test"]["macro_f1"]
    ax.axvline(macro, color=INK_2, lw=1, ls="--", zorder=0)
    ax.text(macro, len(emos) - 0.4, f" macro-F1 = {macro:.3f}", color=INK_2, fontsize=9,
            va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(emos) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test F1")
    ax.set_ylabel("Emotion (share of training tweets)")
    ax.set_title("Per-emotion test F1", pad=14)
    save(fig, out, "svm_per_emotion")


def plot_rbf_heatmap(results, out):
    rbf = [r for r in results if r["kernel"] == "rbf"]
    Cs = sorted({r["C"] for r in rbf})
    gammas = sorted({r["gamma"] for r in rbf})
    grid = np.array([[next(r["jaccard"] for r in rbf if r["C"] == c and r["gamma"] == g)
                      for g in gammas] for c in Cs])
    linear = max(r["jaccard"] for r in results if r["kernel"] == "linear")

    # Scale runs from FLOOR to the linear score, so the darkest blue = "as good as
    # linear" and the differences between the competitive cells stay visible.
    # Collapsed cells (below FLOOR) clip to the lightest step; their numbers still show.
    FLOOR = 0.30
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    top = max(linear, grid.max())
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    im = ax.imshow(grid, cmap=cmap, vmin=FLOOR, vmax=top, aspect="auto")
    for i in range(len(Cs)):
        for j in range(len(gammas)):
            v = grid[i, j]
            dark = v > FLOOR + 0.55 * (top - FLOOR)
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=10,
                    color="white" if dark else INK,
                    fontweight="bold" if v == grid.max() else "normal")
    ax.set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
    ax.set_yticks(range(len(Cs)), [f"{c:g}" for c in Cs])
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    # 2px surface gap between cells.
    ax.set_xticks(np.arange(-0.5, len(gammas)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(Cs)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, extend="min")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, length=0)
    ticks = [FLOOR, 0.35, 0.40, linear]
    cb.set_ticks(ticks, labels=[f"<{FLOOR:.2f}", "0.35", "0.40", f"{linear:.3f} (linear)"])
    cb.set_label("Validation Jaccard", color=INK_2)
    ax.set_title("RBF kernel validation Jaccard across C and gamma")
    save(fig, out, "svm_rbf_heatmap")


def plot_top_words(m, out, emotions):
    tw = m["top_words"]
    fig, axes = plt.subplots(1, len(emotions), figsize=(3.3 * len(emotions), 4.2), sharex=True)
    xmax = max(w for e in emotions for _, w in tw[e]) * 1.18
    for ax, emo in zip(np.atleast_1d(axes), emotions):
        words = tw[emo][::-1]                              # largest at the top
        ax.barh([w for w, _ in words], [v for _, v in words], height=0.62,
                color=SERIES[0], edgecolor="white", linewidth=2)
        ax.set_title(emo, fontsize=11)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, xmax)
        ax.tick_params(axis="y", labelsize=9.5, labelcolor=INK)
    fig.supxlabel("SVM weight", color=INK_2, fontsize=9.5)
    fig.suptitle("Highest-weighted words per emotion", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, out, "svm_top_words")


def plot_threshold_metrics(m, out):
    V = m["threshold_variants"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.26
    x = np.arange(len(METRICS))
    for k, ((key, label), color) in enumerate(zip(VARIANTS, SERIES)):
        vals = [V[key]["test"][mk] for mk, _ in METRICS]
        xs = x + (k - 1) * width
        ax.bar(xs, vals, width=width, color=color, edgecolor="white", linewidth=2, label=label)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, [lab for _, lab in METRICS])
    ax.tick_params(axis="x", labelcolor=INK, labelsize=10)
    ax.set_ylim(0, 0.7)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Test score")
    ax.set_title("Test scores by threshold variant")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.24), labelcolor=INK_2)
    save(fig, out, "svm_threshold_metrics")


def _emotion_rows(m):
    pe = m["threshold_variants"]["default"]["per_emotion_test"]
    return sorted(pe, key=lambda e: pe[e]["train_share"])          # rarest at the bottom


def _dot_rows(ax, emos, values_by_variant):
    """One row per emotion, one dot per variant. Variants are nudged apart vertically
    so equal values stay visible instead of hiding behind each other."""
    offsets = [-0.2, 0.0, 0.2]
    for y, emo in enumerate(emos):
        vals = [values_by_variant[k][emo] for k, _ in VARIANTS]
        ax.plot(vals, [y + o for o in offsets], color=MUTED, lw=1.2, zorder=1)
    for (key, label), color, off in zip(VARIANTS, SERIES, offsets):
        ax.scatter([values_by_variant[key][e] for e in emos], np.arange(len(emos)) + off, s=60,
                   color=color, edgecolor="white", linewidth=1.5, zorder=3, label=label)
    ax.set_yticks(range(len(emos)), emos)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(emos) - 0.4)


def plot_threshold_per_emotion(m, out):
    V = m["threshold_variants"]
    emos = _emotion_rows(m)
    vals = {k: {e: V[k]["per_emotion_test"][e]["f1"] for e in emos} for k, _ in VARIANTS}
    fig, ax = plt.subplots(figsize=(7, 4.8))
    _dot_rows(ax, emos, vals)
    ax.set_yticks(range(len(emos)),
                  [f"{e}  ({V['default']['per_emotion_test'][e]['train_share']:.0%})" for e in emos])
    ax.set_xlim(-0.02, 0.85)
    ax.set_xlabel("Test F1")
    ax.set_ylabel("Emotion (share of training tweets)")
    ax.set_title("Per-emotion test F1 by threshold variant")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.45, -0.25), labelcolor=INK_2,
              handletextpad=0.3)
    save(fig, out, "svm_threshold_per_emotion")


def plot_threshold_pred_rate(m, out):
    V = m["threshold_variants"]
    emos = _emotion_rows(m)
    vals = {k: {e: V[k]["per_emotion_test"][e]["predicted"] / V[k]["per_emotion_test"][e]["test_support"]
                for e in emos} for k, _ in VARIANTS}
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.axvline(1, color=INK_2, lw=1, ls="--", zorder=0)
    _dot_rows(ax, emos, vals)
    ax.set_xlim(-0.03, max(max(v.values()) for v in vals.values()) * 1.08)
    ax.set_xlabel("Predicted count / true count (test set)")
    ax.set_title("Predicted vs. true emotion counts by threshold variant")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.45, -0.25), labelcolor=INK_2,
              handletextpad=0.3)
    save(fig, out, "svm_threshold_pred_rate")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metrics", default=os.path.join(ROOT, "out", "svm_unigram", "metrics.json"))
    ap.add_argument("--kernels", default=os.path.join(ROOT, "out", "svm_kernel_comparison", "validation_results.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "plots"))
    ap.add_argument("--emotions", nargs="+", default=TOP_WORD_EMOTIONS,
                    help="emotions for the top-words figure")
    args = ap.parse_args()

    style()
    os.makedirs(args.out, exist_ok=True)
    with open(args.metrics) as f:
        m = json.load(f)
    if "c_sweep_validation" not in m:
        raise SystemExit(f"{args.metrics} is from an older run; rerun `python margaret_svm_baseline/svm_unigram.py`.")

    print("Writing figures:")
    plot_c_sweep(m, args.out)
    plot_per_emotion(m, args.out)
    if os.path.exists(args.kernels):
        with open(args.kernels) as f:
            plot_rbf_heatmap(json.load(f), args.out)
    else:
        print(f"  (skipped RBF heatmap: run `python margaret_svm_baseline/svm_kernel_comparison.py` first)")
    plot_top_words(m, args.out, args.emotions)
    if "threshold_variants" in m:
        plot_threshold_metrics(m, args.out)
        plot_threshold_per_emotion(m, args.out)
        plot_threshold_pred_rate(m, args.out)


if __name__ == "__main__":
    main()
