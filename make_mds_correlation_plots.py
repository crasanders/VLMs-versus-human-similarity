"""Generate dimension-by-dimension rock-thumbnail correlation plots (Figure 5).

Aligns a model's 8D MDS coordinates onto a target 8D human MDS space via
shape-preserving Procrustes (rotation, reflection, translation, and uniform
scaling — no dimension-wise scaling) and renders all 8 per-dimension scatter
panels using the transparent rock PNG thumbnails.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np

from fit_mds import TARGET_DIM_COLUMNS, rotate_orthogonal_procrustes
from rocklib.loaders import load_mds_coords, load_rock_table

DEFAULT_MODEL_MDS = Path("data/MDS Solutions/ml_encourage_8d_rotated.txt")
DEFAULT_HUMAN_MDS = Path("output/human_mds_subsampling/ml/mds_solutions/mds_pct100_rep00.csv")
DEFAULT_ROCKS_DIR = Path("data/Rocks Library/360 Rocks")
DEFAULT_OUT_DIR = Path("Vision_language_models_learn_the__geometry_of_human_perceptual_space/Figures")

DIM_TITLES = [
    "D1: Lightness",
    "D2: Grain Size",
    "D3: Roughness",
    "D4: Shininess",
    "D5: Organization",
    "D6: Chromaticity",
    "D7: Red/Green Hue",
    "D8: Dimension 8",
]


def align_for_plot(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Apply canonical dimension-equalized orthogonal Procrustes (scaling undone),
    then a single uniform global scale/shift purely for plotting on a shared y = x axis.
    Supports overcomplete source spaces (e.g. 10D source aligned onto 8D target) by
    zero-padding the target during alignment and returning the first target.shape[1] dims.
    """
    n_tgt = target.shape[1]
    if source.shape[1] > n_tgt:
        pad = np.zeros((target.shape[0], source.shape[1] - n_tgt), dtype=float)
        target_padded = np.hstack([target, pad])
    else:
        target_padded = target
    rotated = rotate_orthogonal_procrustes(source, target_padded)[:, :n_tgt]
    tgt_mean = target.mean(axis=0, keepdims=True)
    tgt_c = target - tgt_mean
    scale = float(np.sum(rotated * tgt_c)) / float(np.sum(rotated ** 2))
    return scale * rotated + tgt_mean


def plot_dimension_panel(
    images: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: Path,
    img_scale: float = 0.026,
    fig_size: float = 7.0,
    dpi: int = 250,
) -> float:
    """Render one dimension scatter plot with transparent rock thumbnails."""
    fig, ax = plt.subplots(figsize=(fig_size, fig_size), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Shared axis limits with padding so thumbnails don't clip and y = x is exact
    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    pad = 0.09 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")

    # Dashed y = x equality line underneath thumbnails
    ax.plot(
        [lo - 0.5 * pad, hi + 0.5 * pad],
        [lo - 0.5 * pad, hi + 0.5 * pad],
        color="#222222",
        linestyle="--",
        linewidth=1.3,
        zorder=1,
    )

    for img, x0, y0 in zip(images, x, y):
        ab = AnnotationBbox(
            OffsetImage(img, zoom=img_scale),
            (float(x0), float(y0)),
            xycoords="data",
            frameon=False,
            zorder=2,
        )
        ax.add_artist(ab)

    for spine in ax.spines.values():
        spine.set_visible(False)

    corr = float(np.corrcoef(x, y)[0, 1])
    ax.text(
        0.96,
        0.04,
        f"r = {corr:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=20,
        color="#111111",
        zorder=5,
    )

    ax.set_xlabel(xlabel, fontsize=18, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=18, labelpad=4)
    ax.tick_params(labelsize=14, length=0)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return corr


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 5 MDS correlation panels.")
    parser.add_argument("--model-mds", type=Path, default=DEFAULT_MODEL_MDS, help="Path to model 8D MDS file.")
    parser.add_argument("--human-mds", type=Path, default=DEFAULT_HUMAN_MDS, help="Path to human 8D MDS file.")
    parser.add_argument("--rocks-dir", type=Path, default=DEFAULT_ROCKS_DIR, help="Directory of transparent PNG rock thumbnails.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for panel images.")
    parser.add_argument(
        "--prefix",
        type=str,
        default="ml_gpt4o360_encourage_8d_onto_human_ml_norm7",
        help="Output filename prefix (creates <prefix>-dim{1..8}.png).",
    )
    parser.add_argument("--model-label", type=str, default="GPT-4o", help="X-axis model label.")
    parser.add_argument("--human-label", type=str, default="Human", help="Y-axis human label.")
    parser.add_argument("--no-procrustes", action="store_true", help="Plot raw columns without shape-preserving Procrustes.")
    parser.add_argument("--dims", type=int, nargs="+", default=list(range(1, 9)), help="1-based dimensions to plot.")
    args = parser.parse_args()

    human_mds = load_mds_coords(args.human_mds, n_dims=None)
    model_mds = load_mds_coords(args.model_mds, n_dims=None)
    if args.no_procrustes:
        aligned = model_mds
    else:
        aligned = align_for_plot(model_mds, human_mds)

    png_by_stem = {p.stem: p for p in args.rocks_dir.rglob("*.png")}
    rock_ids, _, _ = load_rock_table(TARGET_DIM_COLUMNS, n_dimensions=8)
    missing_pngs = [rid for rid in rock_ids if rid not in png_by_stem]
    if missing_pngs:
        raise FileNotFoundError(f"Missing {len(missing_pngs)} rock PNGs in {args.rocks_dir}: {missing_pngs[:5]}")
    png_files = [png_by_stem[rid] for rid in rock_ids]
    images = [plt.imread(p) for p in png_files]

    for dim in args.dims:
        idx = dim - 1
        title = DIM_TITLES[idx] if idx < len(DIM_TITLES) else f"D{dim}"
        out_path = args.out_dir / f"{args.prefix}-dim{dim}.png"
        r = plot_dimension_panel(
            images=images,
            x=aligned[:, idx],
            y=human_mds[:, idx],
            xlabel=f"{args.model_label} dimension {dim}",
            ylabel=f"{args.human_label} dimension {dim}",
            title=title,
            save_path=out_path,
        )
        print(f"Dim {dim} ({title}): r = {r:.4f} -> {out_path}")


if __name__ == "__main__":
    main()
