"""Regenerate Figure 3 (size_vs_correlation_scatter.pdf) using total model parameter counts.

Every model family uses total parameter count matching Table A6 (tab:model_characteristics):
  - VLMs: total parameters (e.g., Llama-4-Scout = 109B total, not 17B active)
  - CLIP: total vision + text parameters (RN50=102M, RN101=120M, ViT-B/32=151M,
    ViT-L/14=428M, ViT-H/14=986M, EVA02-E/14-plus=5.0B)
  - Vision classifiers: total parameters (ResNet-50=25.6M, ResNet-101=44.5M,
    ViT-B/32=88.2M, ViT-L/16=304.3M, ViT-H/14=633.5M)

Category-level Pearson r values are imported directly from make_category_correlation_barplot.py
so Figure 2 and Figure 3 share identical correlations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from make_category_correlation_barplot import (
    FAMILY_COLORS,
    PRECOMPUTED_CATEGORY_MODELS,
    compute_local_vlm_correlations,
)

OUT_PDF = Path("Vision_language_models_learn_the__geometry_of_human_perceptual_space/Figures/size_vs_correlation_scatter.pdf")

# Total parameter counts matching Table A6 (tab:model_characteristics)
TOTAL_PARAMS: dict[str, float] = {
    # VLMs (GPT-4o omitted because parameter count is undisclosed)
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

# Hand-tuned (dx_pts, dy_pts, ha, va) label offsets for zero overlap on log-scale axis
LABEL_OFFSETS: dict[str, tuple[float, float, str, str]] = {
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


def main() -> None:
    local_cat, _ = compute_local_vlm_correlations()
    all_cat = list(PRECOMPUTED_CATEGORY_MODELS) + local_cat

    points: list[tuple[str, str, float, float]] = []
    for raw_name, family, r_val in all_cat:
        clean_name = raw_name.replace(" (vision classifier)", "")
        if clean_name not in TOTAL_PARAMS:
            continue  # Omit GPT-4o variants (undisclosed parameter count)
        points.append((clean_name, family, TOTAL_PARAMS[clean_name], r_val))

    if len(points) != len(TOTAL_PARAMS):
        found = {p[0] for p in points}
        missing = sorted(set(TOTAL_PARAMS) - found)
        raise RuntimeError(f"Missing models in Figure 3: {missing}")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "font.size": 10.5,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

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
        dx, dy, ha, va = LABEL_OFFSETS[name]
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
        for fam in (
            "VLMs",
            "CLIP (ViT backbone)",
            "CLIP (ResNet backbone)",
            "Vision classifier (ViT)",
            "Vision classifier (ResNet)",
        )
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=10.5)

    fig.tight_layout()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 3 ({len(points)} models, total parameter count) -> {OUT_PDF}")


if __name__ == "__main__":
    main()
