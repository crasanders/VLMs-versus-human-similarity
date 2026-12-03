"""Generate Figure 2 (category-level), Figure 3 (size vs. correlation), and Figure A2 (item-level).

Computes exact category-level and item-pair correlations directly from saved
360-rock similarity matrices/CSVs for all locally stored VLMs (including GPT-4o
integers-only / argmax-int), combines them with the remaining precomputed
smaller VLM, CLIP, and vision-classifier baselines, and renders all three plots:
  - Figures/category_level_correlations_barplot.png (Figure 2)
  - Figures/size_vs_correlation_scatter.pdf         (Figure 3; total parameter count)
  - Figures/item_level_correlations_barplot_v2.pdf  (Figure A2)

Usage:
    python make_category_correlation_barplot.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import fit_mds
from rocklib.loaders import ROCKS_TABLE_PATH, load_rock_table

HUMAN_SIM_PATH = Path("human_360_similarity_matrix.csv")
FIGURES_DIR = (
    Path("Vision_language_models_learn_the__geometry_of_human_perceptual_space")
    / "Figures"
)
DEFAULT_CATEGORY_OUT = FIGURES_DIR / "category_level_correlations_barplot.png"
DEFAULT_SIZE_SCATTER_OUT = FIGURES_DIR / "size_vs_correlation_scatter.pdf"
DEFAULT_ITEM_OUT = FIGURES_DIR / "item_level_correlations_barplot_v2.pdf"

# Total parameter counts matching Table A6 (tab:model_characteristics)
TOTAL_PARAMS: dict[str, float] = {
    "Llama-4-Scout-109B/17B": 109e9,
    "Qwen2.5-VL-72B": 72e9,
    "Qwen2.5-VL-32B": 32e9,
    "Gemma-3-27B": 27e9,
    "Gemma-3-12B": 12e9,
    "Qwen2.5-VL-7B": 7e9,
    "Gemma-3-4B": 4e9,
    "Qwen2.5-VL-3B": 3e9,
    # CLIP (total vision + text parameters)
    "CLIP EVA02-E/14-plus": 5.0e9,
    "CLIP ViT-H/14": 986e6,
    "CLIP ViT-L/14": 428e6,
    "CLIP ViT-B/32": 151e6,
    "CLIP RN101": 120e6,
    "CLIP RN50": 102e6,
    # Vision classifiers (total parameters)
    "ViT-H/14": 633.5e6,
    "ViT-L/16": 304.3e6,
    "ViT-B/32": 88.2e6,
    "ResNet-101": 44.5e6,
    "ResNet-50": 25.6e6,
}

# Hand-tuned (dx_pts, dy_pts, ha, va) label offsets for Figure 3
SIZE_LABEL_OFFSETS: dict[str, tuple[float, float, str, str]] = {
    "Llama-4-Scout-109B/17B": (0, 9, "center", "bottom"),
    "Qwen2.5-VL-72B": (0, -11, "center", "top"),
    "Gemma-3-27B": (0, 9, "center", "bottom"),
    "Qwen2.5-VL-32B": (0, -11, "center", "top"),
    "Gemma-3-12B": (0, 9, "center", "bottom"),
    "Qwen2.5-VL-7B": (0, 9, "center", "bottom"),
    "Qwen2.5-VL-3B": (0, 9, "center", "bottom"),
    "Gemma-3-4B": (0, 9, "center", "bottom"),
    "CLIP EVA02-E/14-plus": (0, -11, "center", "top"),
    "CLIP ViT-H/14": (0, 9, "center", "bottom"),
    "CLIP ViT-L/14": (0, 9, "center", "bottom"),
    "CLIP ViT-B/32": (6, -3, "left", "top"),
    "CLIP RN101": (0, 9, "center", "bottom"),
    "CLIP RN50": (0, -11, "center", "top"),
    "ViT-H/14": (0, -11, "center", "top"),
    "ViT-L/16": (0, -11, "center", "top"),
    "ViT-B/32": (-6, 6, "right", "bottom"),
    "ResNet-101": (0, 9, "center", "bottom"),
    "ResNet-50": (0, -11, "center", "top"),
}

FAMILY_COLORS = {
    "VLMs": "#1f77b4",
    "CLIP (ViT backbone)": "#2ca02c",
    "CLIP (ResNet backbone)": "#98df8a",
    "Vision classifier (ViT)": "#ff7f0e",
    "Vision classifier (ResNet)": "#ffbb78",
}

# Models whose 360x360 similarity data are not stored locally in this repo
# (values from the original embedding / small-VLM evaluation sweep).
PRECOMPUTED_CATEGORY_MODELS: list[tuple[str, str, float]] = [
    ("Gemma-3-4B", "VLMs", 0.465),
    ("Qwen2.5-VL-3B", "VLMs", 0.558),
    ("Gemma-3-12B", "VLMs", 0.612),
    ("ViT-L/16 (vision classifier)", "Vision classifier (ViT)", 0.613),
    ("ResNet-50 (vision classifier)", "Vision classifier (ResNet)", 0.620),
    ("ResNet-101 (vision classifier)", "Vision classifier (ResNet)", 0.645),
    ("CLIP RN50", "CLIP (ResNet backbone)", 0.677),
    ("ViT-H/14 (vision classifier)", "Vision classifier (ViT)", 0.717),
    ("ViT-B/32 (vision classifier)", "Vision classifier (ViT)", 0.728),
    ("CLIP ViT-B/32", "CLIP (ViT backbone)", 0.754),
    ("CLIP ViT-L/14", "CLIP (ViT backbone)", 0.764),
    ("CLIP RN101", "CLIP (ResNet backbone)", 0.765),
    ("CLIP ViT-H/14", "CLIP (ViT backbone)", 0.788),
    ("Qwen2.5-VL-32B", "VLMs", 0.800),
    ("CLIP EVA02-E/14-plus", "CLIP (ViT backbone)", 0.812),
    ("Qwen2.5-VL-7B", "VLMs", 0.814),
]

PRECOMPUTED_ITEM_MODELS: list[tuple[str, str, float]] = [
    ("Gemma-3-4B", "VLMs", 0.123),
    ("Qwen2.5-VL-3B", "VLMs", 0.226),
    ("Gemma-3-12B", "VLMs", 0.252),
    ("ViT-L/16 (vision classifier)", "Vision classifier (ViT)", 0.261),
    ("ResNet-101 (vision classifier)", "Vision classifier (ResNet)", 0.281),
    ("ResNet-50 (vision classifier)", "Vision classifier (ResNet)", 0.286),
    ("ViT-H/14 (vision classifier)", "Vision classifier (ViT)", 0.310),
    ("CLIP RN50", "CLIP (ResNet backbone)", 0.310),
    ("ViT-B/32 (vision classifier)", "Vision classifier (ViT)", 0.318),
    ("CLIP ViT-B/32", "CLIP (ViT backbone)", 0.338),
    ("Qwen2.5-VL-7B", "VLMs", 0.355),
    ("CLIP ViT-L/14", "CLIP (ViT backbone)", 0.363),
    ("CLIP RN101", "CLIP (ResNet backbone)", 0.369),
    ("CLIP ViT-H/14", "CLIP (ViT backbone)", 0.381),
    ("CLIP EVA02-E/14-plus", "CLIP (ViT backbone)", 0.383),
    ("Qwen2.5-VL-32B", "VLMs", 0.388),
]

LOCAL_VLM_SPECS: list[tuple[str, str, Path]] = [
    ("Gemma-3-27B", "pairs", Path("output/vlm_360/gemma3_27b_360/similarities.csv")),
    ("Qwen2.5-VL-72B", "pairs", Path("output/vlm_360/qwen2_5vl_72b_360/similarities.csv")),
    ("GPT-4o (integers only)", "matrix", Path("output/baseline_360/chatgpt_360_argmax_int_similarity_matrix.csv")),
    ("GPT-4o (baseline)", "matrix", Path("output/baseline_360/chatgpt_360_similarity_matrix.csv")),
    ("GPT-4o (encourage middle)", "matrix", Path("output/encourage_middle_360/chatgpt_encourage_middle_360_similarity_matrix.csv")),
    ("Llama-4-Scout-109B/17B", "pairs", Path("output/vlm_360/llama4_scout_360/similarities.csv")),
]


def category_level_matrix(sim_360: np.ndarray) -> np.ndarray:
    """Average off-diagonal item-pair similarities into a 30x30 category matrix."""
    mat = sim_360.astype(float, copy=True)
    np.fill_diagonal(mat, np.nan)
    cat = np.zeros((30, 30), dtype=float)
    for i in range(30):
        for j in range(30):
            cat[i, j] = np.nanmean(mat[12 * i : 12 * (i + 1), 12 * j : 12 * (j + 1)])
    return cat


def load_pairs_matrix(csv_path: Path, idx_map: dict[str, int]) -> np.ndarray:
    df = pd.read_csv(csv_path)
    c1 = "Rock1" if "Rock1" in df.columns else df.columns[0]
    c2 = "Rock2" if "Rock2" in df.columns else df.columns[1]
    sim_col = [c for c in df.columns if "sim" in c.lower() or "rating" in c.lower()][-1]
    mat = np.full((360, 360), np.nan, dtype=float)
    for r1, r2, val in zip(df[c1], df[c2], df[sim_col]):
        i, j = idx_map[r1], idx_map[r2]
        mat[i, j] = mat[j, i] = float(val)
    return mat


def compute_local_vlm_correlations() -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]]]:
    human_mat = pd.read_csv(HUMAN_SIM_PATH, header=None).to_numpy(dtype=float)
    human_cat = category_level_matrix(human_mat)
    iu_cat = np.triu_indices(30, k=0)
    iu_item = np.triu_indices(360, k=1)
    h_item = human_mat[iu_item]
    valid_h = ~np.isnan(h_item)

    rock_ids, _, _ = load_rock_table(fit_mds.TARGET_DIM_COLUMNS, fit_mds.N_DIMENSIONS, ROCKS_TABLE_PATH)
    idx_map = {rid: idx for idx, rid in enumerate(rock_ids)}

    cat_results: list[tuple[str, str, float]] = []
    item_results: list[tuple[str, str, float]] = []
    for label, fmt, path in LOCAL_VLM_SPECS:
        if fmt == "matrix":
            mat = pd.read_csv(path, header=None).to_numpy(dtype=float)
        else:
            mat = load_pairs_matrix(path, idx_map)
        r_cat = float(pearsonr(human_cat[iu_cat], category_level_matrix(mat)[iu_cat])[0])
        m_item = mat[iu_item]
        ok = valid_h & (~np.isnan(m_item))
        r_item = float(pearsonr(h_item[ok], m_item[ok])[0])
        print(f"  {label:28s}: cat r = {r_cat:.4f} ({r_cat:.3f}) | item r = {r_item:.4f} ({r_item:.3f})")
        cat_results.append((label, "VLMs", r_cat))
        item_results.append((label, "VLMs", r_item))
    return cat_results, item_results


def make_plot(
    rows: list[tuple[str, str, float]],
    out_path: Path,
    *,
    xlabel: str,
    xlim: tuple[float, float],
    xticks: list[float],
    text_offset: float,
) -> None:
    rows_sorted = sorted(rows, key=lambda item: item[2])
    labels = [r[0] for r in rows_sorted]
    colors = [FAMILY_COLORS[r[1]] for r in rows_sorted]
    vals = [r[2] for r in rows_sorted]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.9,
        }
    )

    fig, ax = plt.subplots(figsize=(8.0, 8.2), dpi=300)
    y = np.arange(len(labels))
    ax.barh(y, vals, height=0.78, color=colors, edgecolor="none", zorder=3)

    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, rotation=20, ha="right", va="top")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", labelsize=10)

    ax.set_xlim(*xlim)
    ax.set_ylim(len(labels) - 0.3, -1.0)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, fontsize=11, labelpad=6)

    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, alpha=0.35, color="#999999", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for yi, val in zip(y, vals):
        ax.text(val + text_offset, yi, f"{val:.3f}", va="center", ha="left", fontsize=9.5, color="#111111")

    handles = [
        mpatches.Patch(facecolor=color, label=name)
        for name, color in FAMILY_COLORS.items()
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.01),
        frameon=False,
        fontsize=9.0,
        labelspacing=0.35,
        handlelength=1.8,
        handletextpad=0.6,
        borderaxespad=0.2,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def make_size_scatter(rows: list[tuple[str, str, float]], out_path: Path) -> None:
    """Plot Figure 3: total model parameter count (log scale) vs. category-level Pearson r."""
    points: list[tuple[str, str, float, float]] = []
    for raw_name, family, r_val in rows:
        clean_name = raw_name.replace(" (vision classifier)", "")
        if clean_name not in TOTAL_PARAMS:
            continue  # Omit GPT-4o variants (undisclosed parameter count)
        points.append((clean_name, family, TOTAL_PARAMS[clean_name], r_val))

    if len(points) != len(TOTAL_PARAMS):
        missing = sorted(set(TOTAL_PARAMS) - {p[0] for p in points})
        raise RuntimeError(f"Missing models in Figure 3: {missing}")

    rc = {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 10.5,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(8.6, 6.2))
        ax.set_xscale("log")
        ax.set_xlim(1.1e7, 3.8e11)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, which="both", linestyle="--", linewidth=0.6, color="#D1D5DB", alpha=0.8, zorder=0)

        for name, family, n_params, r_val in points:
            ax.scatter(
                n_params,
                r_val,
                s=62,
                color=FAMILY_COLORS[family],
                edgecolors="#1F2937",
                linewidths=0.75,
                zorder=4,
            )
            dx, dy, ha, va = SIZE_LABEL_OFFSETS[name]
            ax.annotate(
                name,
                xy=(n_params, r_val),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=9.3,
                color="#111827",
                zorder=5,
            )

        ax.set_xlabel("Model size (total parameters, log scale)")
        ax.set_ylabel("Category-level Pearson r with human similarities")

        handles = [
            mpatches.Patch(color=FAMILY_COLORS[fam], label=fam)
            for fam in FAMILY_COLORS
        ]
        ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=10.5)

        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved -> {out_path}")


def main() -> None:
    print("Computing category-level and item-level correlations for local VLMs:")
    local_cat, local_item = compute_local_vlm_correlations()
    all_cat = PRECOMPUTED_CATEGORY_MODELS + local_cat
    make_plot(
        all_cat,
        DEFAULT_CATEGORY_OUT,
        xlabel="Category-level Pearson r with human similarities",
        xlim=(0.0, 0.98),
        xticks=[0.0, 0.2, 0.4, 0.6, 0.8],
        text_offset=0.011,
    )
    make_size_scatter(all_cat, DEFAULT_SIZE_SCATTER_OUT)
    make_plot(
        PRECOMPUTED_ITEM_MODELS + local_item,
        DEFAULT_ITEM_OUT,
        xlabel="Item-pair Pearson r with human similarities",
        xlim=(0.0, 0.51),
        xticks=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        text_offset=0.006,
    )


if __name__ == "__main__":
    main()
