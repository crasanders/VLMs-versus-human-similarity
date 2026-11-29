"""Fit Core (P=3) and Weighted 8D (P=10) GCMs to subsampled GPT-4o MDS spaces and plot
both overlay (GPT-4o vs. Human, ML-MDS & Nonmetric) and standalone zoomed GPT-4o figures.

All MDS spaces (GPT-4o and Human, ML-MDS and Nonmetric) are rotated onto the 7 normative
human dimensions (including x').

Usage:
    python fit_gpt4o_subsampled_gcm.py [--n-jobs -1] [--replot-only]
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import time
from pathlib import Path

from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fit_subsampled_gcm as fsg
from make_jev_plots import GRID, SURFACE, TEXT_PRIMARY

GPT4O_SUBSAMPLING_DIR = Path("output/gpt4o_mds_subsampling")
HUMAN_SUBSAMPLING_DIR = Path("output/human_mds_subsampling")

GPT4O_ML_COLOR = "#7C3AED"        # Purple
GPT4O_NONMETRIC_COLOR = "#0D9488" # Teal
HUMAN_ML_COLOR = "#DC2626"        # Red
HUMAN_NONMETRIC_COLOR = "#D97706" # Amber


def plot_overlay(
    gpt_df: pd.DataFrame,
    hum_df: pd.DataFrame,
    gcm_model: str,
    title_prefix: str,
    out_stem: Path,
) -> None:
    """2-panel (BIC, %Var) overlay comparing GPT-4o and Human (ML-MDS & Nonmetric)."""
    rng_jitter = np.random.default_rng(123)
    pill = dict(boxstyle="round,pad=0.16", facecolor=SURFACE, edgecolor="none", alpha=0.88)

    g_sub = gpt_df[gpt_df["gcm_model"] == gcm_model]
    h_sub = hum_df[hum_df["gcm_model"] == gcm_model]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    panel_specs = [
        ("BIC", "BIC (lower is better)", True, f"A. {title_prefix} BIC"),
        ("pct_var", "% Variance Accounted For (higher is better)", False, f"B. {title_prefix} %Var"),
    ]

    for ax, (col, ylabel, is_k, title) in zip(axes, panel_specs):
        fsg._plot_curve(ax, g_sub[g_sub["mds_mode"] == "ml"], col, GPT4O_ML_COLOR, "GPT-4o encourage (ML-MDS, 7-dim)", rng_jitter, marker="D")
        fsg._plot_curve(ax, g_sub[g_sub["mds_mode"] == "nonmetric"], col, GPT4O_NONMETRIC_COLOR, "GPT-4o encourage (Nonmetric SMACOF, 7-dim)", rng_jitter, marker="s")
        fsg._plot_curve(ax, h_sub[h_sub["mds_mode"] == "ml"], col, HUMAN_ML_COLOR, "Human (ML-MDS, 7-dim)", rng_jitter, marker="o")
        fsg._plot_curve(ax, h_sub[h_sub["mds_mode"] == "nonmetric"], col, HUMAN_NONMETRIC_COLOR, "Human (Nonmetric SMACOF, 7-dim)", rng_jitter, marker="^")

        fsg._finish_axis(ax, ylabel, title, is_bic=is_k)
        ax.set_xlabel("% of Similarity Data", fontsize=10)

        # Annotate 100% endpoints cleanly
        ann_specs = [
            (g_sub[g_sub["mds_mode"] == "nonmetric"], GPT4O_NONMETRIC_COLOR, -13, 8),
            (h_sub[h_sub["mds_mode"] == "ml"], HUMAN_ML_COLOR, 9, -15),
            (h_sub[h_sub["mds_mode"] == "nonmetric"], HUMAN_NONMETRIC_COLOR, 9, -15),
        ]
        for sub_df, c_col, dy_bic, dy_pv in ann_specs:
            m100 = float(sub_df.loc[sub_df["pct"] == 100, col].mean())
            fmt100 = f"{m100:,.0f}" if col != "pct_var" else f"{m100:.1f}%"
            ax.annotate(
                fmt100,
                (100, m100),
                textcoords="offset points",
                xytext=(-2, dy_bic if col != "pct_var" else dy_pv),
                ha="right",
                fontsize=8.4,
                fontweight="bold",
                color=c_col,
                bbox=pill,
                zorder=6,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor=SURFACE,
        edgecolor=GRID,
        fontsize=8.8,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        f"{title_prefix} Fit vs. Similarity Data Amount: GPT-4o vs. Human (ML-MDS & Nonmetric, 7-Dim Rotated)",
        x=0.01,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    fsg.save_fig(fig, out_stem)


def plot_gpt4o_zoom(
    gpt_df: pd.DataFrame,
    hum_df: pd.DataFrame,
    gcm_model: str,
    title_prefix: str,
    out_stem: Path,
) -> None:
    """2-panel (BIC, %Var) zoomed standalone GPT-4o subsampling plot with 100% Human ML-MDS reference."""
    rng_jitter = np.random.default_rng(456)
    pill = dict(boxstyle="round,pad=0.16", facecolor=SURFACE, edgecolor="none", alpha=0.88)

    g_sub = gpt_df[gpt_df["gcm_model"] == gcm_model]
    h_ml100 = hum_df[(hum_df["gcm_model"] == gcm_model) & (hum_df["mds_mode"] == "ml") & (hum_df["pct"] == 100)]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7))
    panel_specs = [
        ("BIC", "BIC (lower is better)", True, f"A. {title_prefix} BIC (GPT-4o Zoom)"),
        ("pct_var", "% Variance Accounted For (higher is better)", False, f"B. {title_prefix} %Var (GPT-4o Zoom)"),
    ]

    for ax, (col, ylabel, is_k, title) in zip(axes, panel_specs):
        g_ml = g_sub[g_sub["mds_mode"] == "ml"]
        g_nm = g_sub[g_sub["mds_mode"] == "nonmetric"]
        fsg._plot_curve(ax, g_ml, col, GPT4O_ML_COLOR, "GPT-4o encourage (ML-MDS, 7-dim rotated)", rng_jitter, marker="D")
        fsg._plot_curve(ax, g_nm, col, GPT4O_NONMETRIC_COLOR, "GPT-4o encourage (Nonmetric SMACOF, 7-dim rotated)", rng_jitter, marker="s")

        h_val = float(h_ml100[col].mean())
        h_bic = float(h_ml100["BIC"].mean())
        h_pv = float(h_ml100["pct_var"].mean())
        ax.axhline(
            h_val,
            color=HUMAN_ML_COLOR,
            linestyle=":",
            linewidth=1.8,
            label=f"100% Human ML-MDS (BIC {h_bic:,.0f}, {h_pv:.1f}%)",
            zorder=2.5,
        )

        fsg._finish_axis(ax, ylabel, title, is_bic=is_k)
        ax.set_xlabel("% of GPT-4o Similarity Pairs (64,620 total)", fontsize=10)

        for sub_df, c_col, dy10_bic, dy10_pv, dy100_bic, dy100_pv in [
            (g_ml, GPT4O_ML_COLOR, 9, -15, 9, -15),
            (g_nm, GPT4O_NONMETRIC_COLOR, -14, 8, -14, 8),
        ]:
            m10 = float(sub_df.loc[sub_df["pct"] == 10, col].mean())
            m100 = float(sub_df.loc[sub_df["pct"] == 100, col].mean())
            fmt10 = f"{m10:,.0f}" if col != "pct_var" else f"{m10:.1f}%"
            fmt100 = f"{m100:,.0f}" if col != "pct_var" else f"{m100:.1f}%"
            ax.annotate(
                fmt10, (10, m10), textcoords="offset points",
                xytext=(6, dy10_bic if col != "pct_var" else dy10_pv), ha="left",
                fontsize=8.4, fontweight="bold", color=c_col, bbox=pill, zorder=6,
            )
            ax.annotate(
                fmt100, (100, m100), textcoords="offset points",
                xytext=(-2, dy100_bic if col != "pct_var" else dy100_pv), ha="right",
                fontsize=8.4, fontweight="bold", color=c_col, bbox=pill, zorder=6,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor=SURFACE,
        edgecolor=GRID,
        fontsize=8.8,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        f"{title_prefix}: Subsampled GPT-4o (encourage_middle) ML-MDS vs. Nonmetric MDS (7-Dim Rotated)",
        x=0.01,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    fsg.save_fig(fig, out_stem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpt4o-dir", type=Path, default=GPT4O_SUBSAMPLING_DIR)
    parser.add_argument("--human-dir", type=Path, default=HUMAN_SUBSAMPLING_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replot-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gcm_dir = args.gpt4o_dir / "gcm"
    plots_dir = gcm_dir / "plots"
    fits_csv = gcm_dir / "gcm_fits_all.csv"
    summary_csv = gcm_dir / "gcm_summary_by_pct.csv"

    if args.replot_only:
        gpt_fits = pd.read_csv(fits_csv)
    else:
        summary_df = pd.read_csv(args.gpt4o_dir / "summary_all.csv")
        probs, freqs, train_idx, m_cat = fsg.load_categorization_data()
        expected_rock_ids = fsg.load_igneous_rock_ids()

        print(f"Fitting Core & Weighted 8D GCMs across {len(summary_df)} GPT-4o MDS solutions...", flush=True)
        t0 = time.perf_counter()
        rows_nested = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(fsg.fit_single_mds_row)(
                row_meta=row._asdict(),
                expected_rock_ids=expected_rock_ids,
                probs=probs,
                freqs=freqs,
                train_idx=train_idx,
                m_cat=m_cat,
                base_seed=args.seed,
            )
            for row in summary_df.itertuples(index=False)
        )
        elapsed = time.perf_counter() - t0
        gpt_fits = (
            pd.DataFrame([r for pair in rows_nested for r in pair])
            .sort_values(["gcm_model", "mds_mode", "pct", "rep"])
            .reset_index(drop=True)
        )
        gcm_dir.mkdir(parents=True, exist_ok=True)
        gpt_fits.to_csv(fits_csv, index=False)

        agg = fsg.format_summary_table(gpt_fits)
        agg.to_csv(summary_csv, index=False)
        print(f"Completed {len(gpt_fits)} GCM fits in {elapsed:.1f}s -> {fits_csv}", flush=True)
        print("\n=== GPT-4o Subsampling GCM Summary by % ===")
        print(
            agg[["gcm_model", "mds_mode", "pct", "BIC_mean", "BIC_sd", "pct_var_mean", "pct_var_sd"]]
            .round({"BIC_mean": 1, "BIC_sd": 1, "pct_var_mean": 2, "pct_var_sd": 2})
            .to_string(index=False)
        )

    human_fits = pd.read_csv(args.human_dir / "gcm" / "gcm_fits_all.csv")
    plot_overlay(gpt_fits, human_fits, "core", "Core GCM (8D, P = 3)", plots_dir / "gcm_core_gpt4o_vs_human")
    plot_overlay(gpt_fits, human_fits, "weighted8d", "Weighted 8D GCM (P = 10)", plots_dir / "gcm_weighted8d_gpt4o_vs_human")
    plot_gpt4o_zoom(gpt_fits, human_fits, "core", "Core GCM (8D, P = 3)", plots_dir / "gcm_core_gpt4o_zoom")
    plot_gpt4o_zoom(gpt_fits, human_fits, "weighted8d", "Weighted 8D GCM (P = 10)", plots_dir / "gcm_weighted8d_gpt4o_zoom")
    print(f"\nSaved 4 2-panel plot pairs (PNG + PDF) to {plots_dir}")


if __name__ == "__main__":
    main()
