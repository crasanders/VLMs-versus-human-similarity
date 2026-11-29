"""Shared Matplotlib styling and subsampling plot helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

ML_COLOR = "#DC2626"
METRIC_COLOR = "#2563EB"
NONMETRIC_COLOR = "#D97706"
WEIGHTED_COLOR = "#059669"
GPT4O_COLOR = "#7C3AED"
LLAMA_COLOR = "#0D9488"
HUMAN_COLOR = "#111827"
QWEN_COLOR = "#6B7280"
CLIP_COLOR = "#9CA3AF"


def apply_plot_style() -> None:
    """Apply consistent publication-style Matplotlib rcParams."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )


def style_axes(ax: plt.Axes) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, path_stem: Path, dpi: int = 250) -> None:
    """Save a figure as both PNG and PDF and close it."""
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def format_thousands(x: float, _pos: int) -> str:
    return f"{int(round(x)):,}"


def plot_subsampling_curve(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric_col: str,
    color: str,
    label: str,
    rng_jitter: np.random.Generator,
    marker: str = "o",
) -> None:
    """Plot replicate scatter dots, mean curve, and +-1 SD shaded band across percentages."""
    pcts = np.sort(df["pct"].unique())
    means = np.array([df.loc[df["pct"] == p, metric_col].mean() for p in pcts])
    stds = np.array([df.loc[df["pct"] == p, metric_col].std(ddof=1) for p in pcts])

    jitter = rng_jitter.uniform(-1.1, 1.1, size=len(df))
    ax.scatter(
        df["pct"].to_numpy() + jitter,
        df[metric_col].to_numpy(),
        s=18,
        color=color,
        alpha=0.30,
        edgecolors="none",
        zorder=2,
    )
    ax.fill_between(pcts, means - stds, means + stds, color=color, alpha=0.16, zorder=3)
    ax.plot(
        pcts,
        means,
        color=color,
        linewidth=2.3,
        marker=marker,
        markersize=5.5,
        markeredgecolor=SURFACE,
        markeredgewidth=0.8,
        label=label,
        zorder=4,
    )


def finish_subsampling_axis(
    ax: plt.Axes,
    ylabel: str,
    title: str,
    is_bic: bool = False,
    xlabel: str = "% of Human Similarity Data",
    xlim: tuple[float, float] = (4, 106),
) -> None:
    style_axes(ax)
    ax.set_xticks(list(range(10, 101, 10)))
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
    if is_bic:
        ax.yaxis.set_major_formatter(FuncFormatter(format_thousands))
