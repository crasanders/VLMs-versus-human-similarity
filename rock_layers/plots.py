"""Reproduce the rock similarity figures from per-layer, final and pairwise scores."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

_FAMILY_STYLE = {
    "VLMs": ("#1f77b4", "o"),
    "DINOv3": ("#9467bd", "P"),
    "CLIP (ViT backbone)": ("#2ca02c", "s"),
    "CLIP (ResNet backbone)": ("#98df8a", "D"),
    "Vision classifier (ViT)": ("#ff7f0e", "^"),
    "Vision classifier (ResNet)": ("#ffbb78", "v"),
}
_VLM_COLOR = _FAMILY_STYLE["VLMs"][0]
_EDGE = "#253039"


def _label(name):
    return name.replace(" (vision classifier)", " (classifier)").replace(
        "Llama-4-Scout-109B/17B", "Llama-4 Scout"
    )


def _family_key(fig, markers=False):
    if markers:
        handles = [
            Line2D([], [], linestyle="none", marker=marker, markersize=8,
                   markerfacecolor=color, markeredgewidth=0.6, markeredgecolor=_EDGE)
            for color, marker in _FAMILY_STYLE.values()
        ]
    else:
        handles = [Patch(facecolor=color) for color, _ in _FAMILY_STYLE.values()]
    fig.legend(handles, list(_FAMILY_STYLE), ncol=3, loc="upper center", frameon=False,
               handletextpad=0.6, columnspacing=2, borderaxespad=0.15, labelspacing=0.5,
               fontsize=11 if markers else 10, handlelength=1.6)


def _bars(data, col, path, *, ceiling=None):
    data = data.sort_values(col)
    fig = Figure(figsize=(7.5, 6.65))
    ax = fig.subplots()
    fig.subplots_adjust(top=0.91, bottom=0.095, left=0.33, right=0.99)
    y = np.arange(len(data))
    ax.barh(y, data[col], color=[_FAMILY_STYLE[k][0] for k in data.family], height=0.69)
    ax.set_yticks(y, [_label(v) for v in data.model], fontsize=9)
    ax.set_ylim(len(y) - 0.4, -0.6)
    ax.bar_label(ax.containers[0], fmt="%.3f", padding=4, fontsize=8.7)
    ax.set_xlim(0, 1 if col == "category_r" else 0.52)
    if ceiling is not None:
        ax.axvline(ceiling, color=_EDGE, linestyle="--", linewidth=1.1)
        ax.annotate(f"Estimated noise ceiling ({ceiling:.3f})", (ceiling, 0.5),
                    xycoords=("data", "axes fraction"), xytext=(-4, 0), textcoords="offset points",
                    rotation=90, ha="right", va="center", fontsize=9, color=_EDGE)
    level = "Category" if col == "category_r" else "Item"
    ax.set_xlabel(f"{level}-level Pearson $r$ with human similarities")
    ax.grid(axis="x", color="0.88", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    _family_key(fig)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)


# Offsets in points for labels that would overlap their neighbors.
_LABEL_OFFSETS = {
    "tv_rn101": (-7, 8, "right"),
    "tv_b32": (-9, 3, "right"),
    "clip_rn101": (-9, 5, "right"),
    "clip_b32": (-3, -13, "center"),
    "clip_l14": (8, -4, "left"),
    "clip_h14": (0, 14, "center"),
    "dino_l16": (0, 14, "center"),
    "llama4_17b": (0, 13, "center"),
    "qwen2_5vl_72b": (10, -13, "center"),
    "qwen2_5vl_32b": (6, -13, "center"),
    "qwen2_5vl_7b": (-6, 13, "center"),
    "gemma3_27b": (-10, 4, "right"),
    "gemma3_12b": (0, 13, "center"),
}


def _size_plot(data, path):
    data = data.dropna(subset=["total_params"])
    fig = Figure(figsize=(8.5, 5.8))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.115, top=0.9)
    ax.set_xscale("log")
    ax.set_xlim(1e7, 10**11.4)
    ax.set_ylim(0.4, 1)
    ax.set_xticks([1e7, 1e8, 1e9, 1e10, 1e11], ["10M", "100M", "1B", "10B", "100B"])
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])
    ax.tick_params(labelsize=11)
    ax.grid(color="#d8dfe6", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Model size (total parameters, log scale)", fontsize=12)
    ax.set_ylabel("Category-level Pearson $r$ with human similarities", fontsize=12)
    for row in data.itertuples():
        x, y = row.total_params, row.category_r
        color, marker = _FAMILY_STYLE[row.family]
        ax.scatter(x, y, marker=marker, s=61, facecolor=color,
                   edgecolor=_EDGE, linewidth=0.6, zorder=3)
        name = _label(row.model).replace(" (classifier)", "")
        below = -12 if row.model_id.startswith("tv_") else -13
        dx, dy, align = _LABEL_OFFSETS.get(row.model_id, (0, below, "center"))
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=align, va="center", fontsize=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    _family_key(fig, markers=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)


def _scatter_grid(data, values, path):
    subset = data[data.family.eq("VLMs") & data.model_id.ne("gpt4o_argmax")]
    fig = Figure(figsize=(10.2, 4.7))
    axes = fig.subplots(2, 5, sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.35, wspace=0.15, left=0.075, right=0.932, top=0.91, bottom=0.14)
    human = values.human_retained253
    for ax, row in zip(axes.flat, subset.sort_values("item_r", ascending=False).itertuples()):
        hb = ax.hexbin(human, values[row.model_id], gridsize=45, mincnt=1, norm=LogNorm(1, 4000),
                       cmap="Blues", linewidths=0.05, extent=(1, 9, 1, 9), rasterized=True)
        ax.plot([1, 9], [1, 9], lw=0.7, ls="--", color="#c27b46")
        name = _label(row.model)
        ax.set_title(f"{name}\n$r$ = {row.item_r:.3f}", fontsize=8.3 if len(name) > 20 else 9)
        ax.set(aspect="equal", xlim=(0.8, 9.2), ylim=(0.8, 9.2), xticks=[1, 5, 9], yticks=[1, 5, 9])
        ax.tick_params(labelsize=8)
    cbar = fig.colorbar(
        hb, cax=fig.add_axes([0.947, 0.17, 0.013, 0.69]), ticks=[1, 10, 100, 1000, 4000]
    )
    cbar.set_ticklabels(["1", "10", "100", "1,000", "4,000"])
    cbar.ax.tick_params(labelsize=8)
    cbar.ax.set_title("Pairs", fontsize=9)
    fig.supxlabel("Human similarity rating", fontsize=12)
    fig.supylabel("Model similarity rating", fontsize=12)
    fig.savefig(path, dpi=220, bbox_inches="tight")


def _rating_histograms(values, path):
    sources = [
        ("Human", "human_retained253", "#555555"),
        ("GPT-4o (baseline)", "gpt4o_baseline", _VLM_COLOR),
        ("GPT-4o (encourage middle)", "gpt4o_encourage", _VLM_COLOR),
    ]
    fig = Figure(figsize=(8.0, 2.55))
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    edges = np.arange(0.75, 9.5, 0.5)
    weights = np.full(len(values), 100 / len(values))
    for ax, (title, col, color) in zip(axes, sources):
        ax.hist(values[col], bins=edges, weights=weights, color=color, edgecolor="white", linewidth=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([1, 3, 5, 7, 9])
        ax.set_xlim(0.7, 9.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Image pairs (%)")
    fig.supxlabel("Mean similarity rating", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


# Color, marker and horizontal position within the shaded final-output band.
_LAYER_STYLES = {
    "Vision classifiers": {
        "tv_rn50": ("#e18c36", "v", 1.10),
        "tv_rn101": ("#a85b15", "D", 1.14),
        "tv_b32": ("#ff7f0e", "^", 1.10),
        "tv_l16": ("#bd4709", "s", 1.18),
        "tv_h14": ("#733010", "o", 1.18),
    },
    "CLIP image towers": {
        "clip_rn50": ("#77b94f", "v", 1.10),
        "clip_rn101": ("#538322", "D", 1.14),
        "clip_b32": ("#2ca02c", "^", 1.10),
        "clip_l14": ("#298769", "s", 1.18),
        "clip_h14": ("#005c32", "o", 1.10),
        "clip_eva": ("#102e23", "P", 1.18),
    },
    "DINOv3": {
        "dino_l16": ("#654098", "o", 1.10),
        "dino_l16_patch": ("#a474c8", "s", 1.14),
        "dino_7b16": ("#390e60", "D", 1.18),
    },
}


def _marker_indices(x, y, offset, occupied, y_gap):
    """Choose the nearest available block at each fifth of the curve."""
    available = np.ones(len(x), dtype=bool)
    for x0, y0 in occupied:
        available &= (abs(x - x0) >= 0.039) | (abs(y - y0) >= y_gap)

    marks = []
    targets = np.linspace(0, len(x) - 1, 6)[1:-1].round() + offset
    for target in targets:
        candidates = np.flatnonzero(available)
        if not len(candidates):
            break
        j = candidates[abs(candidates - target).argmin()]
        marks.append(j)
        occupied.append((x[j], y[j]))
        available &= abs(x - x[j]) >= 0.12
    return marks


def _layer_legend(ax, styles, names):
    handles = []
    for mid, (color, marker, _) in styles.items():
        name = names[mid].removeprefix("CLIP ").removeprefix("DINOv3 ")
        name = name.removesuffix(" (vision classifier)")
        if mid == "dino_l16":
            name += " (class token)"
        if mid == "dino_7b16":
            name += " (final)"
        handles.append(Line2D([], [], color=color, marker=marker, ms=5.4, label=name,
                              ls="" if mid == "dino_7b16" else "-", lw=1.5))
    ax.legend(handles=handles, loc="lower left", fontsize=8.7, frameon=True, framealpha=1,
              ncol=2 if len(styles) == 3 else 3, columnspacing=0.8,
              handletextpad=0.34, handlelength=1.48)


def _plot_layers(layers, finals, path):
    fig = Figure(figsize=(9, 8.2))
    axes = fig.subplots(3, 2, sharex=True, sharey="col")
    fig.subplots_adjust(top=0.91, bottom=0.08, left=0.092, right=0.995, hspace=0.15, wspace=0.16)
    benchmark = dict(color=_VLM_COLOR, linestyle=(0, (3, 2)), lw=1.25)
    out_fill = "#e9edf1"
    scores = finals.set_index("model_id")
    frames = {
        mid: frame[frame.layer.ne("final")].sort_values("block")
        for mid, frame in layers.groupby("model_id")
    }
    for row, (family, styles) in enumerate(_LAYER_STYLES.items()):
        for col, metric in enumerate(["category_r", "item_r"]):
            ax = axes[row, col]
            ax.axvspan(1.065, 1.215, facecolor=out_fill, zorder=-1)
            ax.axhline(scores.at["gpt4o_encourage", metric], **benchmark, zorder=1)
            occupied = []
            for i, (mid, style) in enumerate(styles.items()):
                blocks = frames[mid]
                final = scores.at[mid, metric]
                color, marker, out_x = style
                if not blocks.empty:
                    x = blocks.block.to_numpy() / blocks.block.max()
                    y = blocks[metric].to_numpy()
                    marks = _marker_indices(x, y, i % 3 - 1, occupied, 0.055 if col == 0 else 0.029)
                    ax.plot(x, y, color=color, lw=1.35)
                    ax.plot(x[marks], y[marks], color=color, ls="", marker=marker,
                            ms=4.8, mec="white", mew=0.35, zorder=4)
                    ax.plot([x[-1], out_x], [y[-1], final], lw=1, color=color, linestyle=":")
                ax.plot(out_x, final, marker=marker, ls="", mec="white", mew=0.45,
                        ms=6, color=color, zorder=4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#dddddd", lw=0.5)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MultipleLocator(0.2 if col == 0 else 0.1))
            ax.set(ylim=(0, 1.0 if col == 0 else 0.52), xlim=(0, 1.22))
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.14], ["0", ".25", ".50", ".75", "1", "Out"])
        axes[row, 0].set_ylabel(f"{family}\nPearson $r$")
        _layer_legend(axes[row, 0], styles, scores["model"])
    for col, title in enumerate(["Category-level similarity", "Item-level similarity"]):
        axes[0, col].set_title(title, fontweight="semibold")
        axes[-1, col].set_xlabel("Fraction of network blocks traversed")
    key = [
        Line2D([], [], **benchmark, label="GPT-4o, encourage-middle prompt"),
        Patch(facecolor=out_fill, edgecolor="#c6cdd3", label="Native final output (Out)"),
    ]
    fig.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, 1.007),
               ncol=2, frameon=False, fontsize=10)
    fig.savefig(path, bbox_inches="tight")


def make_figures(scores: pd.DataFrame, ratings: pd.DataFrame, out: Path, *, category_ceiling=None) -> None:
    """Write six PDFs for Experiment 1 using the complete score and item-pair tables.

    The DINOv3 patch mean appears only in the layer profiles. The histograms
    and item scatterplots use the same pairs observed in the human data.
    """
    layers = scores[scores.family != "VLMs"]
    finals = scores[scores.layer == "final"]
    data = finals[finals.model_id.ne("dino_l16_patch")]
    observed = ratings.dropna(subset=["human_retained253"])
    out.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42, "font.size": 10, "font.family": "DejaVu Sans"}):
        _bars(data, "category_r", out / "category_correlations.pdf", ceiling=category_ceiling)
        _size_plot(data, out / "size_vs_correlation.pdf")
        _rating_histograms(observed, out / "rating_histograms.pdf")
        _bars(data, "item_r", out / "item_correlations.pdf")
        _scatter_grid(data, observed, out / "item_scatter.pdf")
        _plot_layers(layers, finals, out / "layer_alignment.pdf")
