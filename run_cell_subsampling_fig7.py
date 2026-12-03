"""Cell-based 8D ML-MDS + Core GCM subsampling analysis for Figure 7.

Places all three curves on the same physical x-axis: percentage of the complete
360x360 rock-pair matrix (64,620 unique pairs) observed.

  1. Noiseless GPT-4o (encourage middle): 10%--100% of all 64,620 cells
     (reuses precomputed 8D ML-MDS Core GCM fits from output/gpt4o_mds_subsampling).
  2. Noisy GPT-4o (encourage middle): 10%--100% of all 64,620 cells (including
     83.25% = 53,798 cells), where every cell has human-matched per-cell rating
     counts n_ij (exact human n_ij on the 53,798 human-observed cells; empirical
     within-/between-category human n_ij draws on the remaining 10,822 cells) and
     n_ij independent discrete integer ratings drawn from GPT-4o's temperature-scaled
     (T = 5.5) token-probability distribution.
  3. Human Responses: 10%--80% plus 83.25% (all 53,798 observed human cells),
     sampling unique observed cells without replacement while retaining each
     cell's empirical mean rating and trial count n_ij (reuses precomputed 100%
     human ML-MDS Core GCM fits at 83.25%).

Usage:
    python run_cell_subsampling_fig7.py [--workers 10] [--n-init 3]
    python run_cell_subsampling_fig7.py --replot-only
"""

from __future__ import annotations

from rocklib import pin_blas_threads

pin_blas_threads()

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

import fit_gcm
import fit_mds
from rocklib.loaders import N_IGNEOUS, N_ROCKS, ROCKS_TABLE_PATH, load_human_trials, load_rock_table
from rocklib.logprobs import load_logprob_matrix_from_raw
from rocklib.plotting import (
    GPT4O_COLOR,
    GRID,
    METRIC_COLOR,
    ML_COLOR,
    SURFACE,
    apply_plot_style,
    finish_subsampling_axis,
    save_fig,
)

TOTAL_PAIRS = N_ROCKS * (N_ROCKS - 1) // 2  # 64,620
HUMAN_OBSERVED_PAIRS = 53798
HUMAN_MAX_PCT = 100.0 * HUMAN_OBSERVED_PAIRS / TOTAL_PAIRS  # 83.25286%

OUT_DIR = Path("output/cell_subsampling_fig7")
FITS_CSV = OUT_DIR / "cell_subsampling_fits.csv"
SUMMARY_CSV = OUT_DIR / "cell_subsampling_summary.csv"
PLOT_STEM = OUT_DIR / "gcm_core_ml_3way"
MANUSCRIPT_FIG = (
    Path("Vision_language_models_learn_the__geometry_of_human_perceptual_space")
    / "Figures"
    / "gcm_core_ml_3way.png"
)

HUMAN_CELL_PCTS = [10, 20, 30, 40, 50, 60, 70, 80]
NOISY_CELL_PCTS = [10, 20, 30, 40, 50, 60, 70, 80, HUMAN_MAX_PCT, 90, 100]

# Worker globals (initialized once per worker process)
_WORKER_CTX: dict = {}


def _build_human_cell_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate all 117,645 human trials into per-pair (i, j, mean_sim, cnt) arrays."""
    trials = load_human_trials()
    sums = np.zeros((N_ROCKS, N_ROCKS), dtype=float)
    cnts = np.zeros((N_ROCKS, N_ROCKS), dtype=int)
    ra = trials[:, 0].astype(int)
    rb = trials[:, 1].astype(int)
    np.add.at(sums, (ra, rb), trials[:, 2])
    np.add.at(cnts, (ra, rb), 1)
    sums = sums + sums.T
    cnts = cnts + cnts.T
    iu_i, iu_j = np.triu_indices(N_ROCKS, 1)
    pair_cnts = cnts[iu_i, iu_j]
    obs_mask = pair_cnts > 0
    obs_means = np.zeros(TOTAL_PAIRS, dtype=float)
    obs_means[obs_mask] = sums[iu_i[obs_mask], iu_j[obs_mask]] / pair_cnts[obs_mask]
    return iu_i, iu_j, obs_means, pair_cnts, obs_mask


def _build_gpt4o_temp_probs(temperature: float) -> np.ndarray:
    """Return (64620, 9) temperature-scaled probabilities in canonical triu_indices(360, 1) order."""
    rock_ids, _, _ = load_rock_table(fit_mds.TARGET_DIM_COLUMNS, fit_mds.N_DIMENSIONS, ROCKS_TABLE_PATH)
    idx_map = {rid: idx for idx, rid in enumerate(rock_ids)}
    sim_df = pd.read_csv(fit_mds.GPT4O_ENCOURAGE_SIM_CSV)
    lps_by_idx = load_logprob_matrix_from_raw(fit_mds.GPT4O_ENCOURAGE_RAW, TOTAL_PAIRS)

    scaled = lps_by_idx / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)

    r1 = sim_df["Rock1"].map(idx_map).to_numpy(dtype=int)
    r2 = sim_df["Rock2"].map(idx_map).to_numpy(dtype=int)
    pair_idx = sim_df["index"].to_numpy(dtype=int)
    a, b = np.minimum(r1, r2), np.maximum(r1, r2)

    # Map to canonical upper-triangle order
    iu_i, iu_j = np.triu_indices(N_ROCKS, 1)
    key_to_triu = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(iu_i, iu_j))}
    probs_triu = np.zeros((TOTAL_PAIRS, 9), dtype=float)
    for ai, bi, pidx in zip(a, b, pair_idx):
        probs_triu[key_to_triu[(int(ai), int(bi))]] = probs[int(pidx)]
    return probs_triu


def _init_worker(
    iu_i: np.ndarray,
    iu_j: np.ndarray,
    human_means: np.ndarray,
    human_cnts: np.ndarray,
    human_obs_idx: np.ndarray,
    gpt_probs_triu: np.ndarray,
    probs_cat: np.ndarray,
    freqs_cat: np.ndarray,
    train_idx: np.ndarray,
    m_cat: int,
    n_init: int,
    max_iter: int,
) -> None:
    pin_blas_threads()
    same_cat = (iu_i // 12) == (iu_j // 12)
    obs_within_cnts = human_cnts[(human_cnts > 0) & same_cat]
    obs_between_cnts = human_cnts[(human_cnts > 0) & (~same_cat)]
    _WORKER_CTX.update(
        {
            "iu_i": iu_i,
            "iu_j": iu_j,
            "human_means": human_means,
            "human_cnts": human_cnts,
            "human_obs_idx": human_obs_idx,
            "same_cat": same_cat,
            "obs_within_cnts": obs_within_cnts,
            "obs_between_cnts": obs_between_cnts,
            "gpt_probs_triu": gpt_probs_triu,
            "gpt_cdf_triu": np.cumsum(gpt_probs_triu, axis=1),
            "probs_cat": probs_cat,
            "freqs_cat": freqs_cat,
            "train_idx": train_idx,
            "m_cat": m_cat,
            "n_init": n_init,
            "max_iter": max_iter,
        }
    )
    _WORKER_CTX["gpt_cdf_triu"][:, -1] = 1.0


def _sample_connected_cells(
    pool_idx: np.ndarray,
    n_keep: int,
    iu_i: np.ndarray,
    iu_j: np.ndarray,
    seed: int,
    max_attempts: int = 500,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if n_keep >= len(pool_idx):
        return pool_idx.copy()
    for _ in range(max_attempts):
        sel = rng.choice(pool_idx, size=n_keep, replace=False)
        mask = np.zeros((N_ROCKS, N_ROCKS), dtype=bool)
        si, sj = iu_i[sel], iu_j[sel]
        mask[si, sj] = True
        mask[sj, si] = True
        if int(mask.sum(axis=1).min()) < 1:
            continue
        if connected_components(mask, directed=False)[0] == 1:
            return sel
    raise RuntimeError(f"Failed to draw connected cell sample of size {n_keep}")


def _run_one_task(task: tuple[str, float, int]) -> dict:
    source, pct, rep = task
    t0 = time.perf_counter()
    ctx = _WORKER_CTX
    iu_i, iu_j = ctx["iu_i"], ctx["iu_j"]

    n_keep = HUMAN_OBSERVED_PAIRS if abs(pct - HUMAN_MAX_PCT) < 1e-3 else int(round(TOTAL_PAIRS * pct / 100.0))
    seed_base = (100000 if source == "human_cell" else 200000) + int(round(pct * 100)) * 100 + rep

    if source == "human_cell":
        sel = _sample_connected_cells(ctx["human_obs_idx"], n_keep, iu_i, iu_j, seed=seed_base)
        sel_means = ctx["human_means"][sel]
        sel_cnts = ctx["human_cnts"][sel]
    else:
        # Build full-matrix human-matched n_ij counts for all 64,620 cells, then draw
        # n_ij independent discrete ratings per selected cell from GPT-4o (T=5.5).
        rng_noise = np.random.default_rng(900000 + rep * 997 + int(round(pct * 100)))
        full_cnts = ctx["human_cnts"].copy()
        unobs = full_cnts == 0
        unobs_w = unobs & ctx["same_cat"]
        unobs_b = unobs & (~ctx["same_cat"])
        full_cnts[unobs_w] = rng_noise.choice(ctx["obs_within_cnts"], size=int(unobs_w.sum()), replace=True)
        full_cnts[unobs_b] = rng_noise.choice(ctx["obs_between_cnts"], size=int(unobs_b.sum()), replace=True)

        all_idx = np.arange(TOTAL_PAIRS, dtype=int)
        sel = _sample_connected_cells(all_idx, n_keep, iu_i, iu_j, seed=seed_base)
        sel_cnts = full_cnts[sel]

        # Vectorized draw of sum(sel_cnts) discrete integers in {1..9}
        rep_pairs = np.repeat(sel, sel_cnts)
        u = rng_noise.random(len(rep_pairs))
        cdfs = ctx["gpt_cdf_triu"][rep_pairs]
        drawn = (np.argmax(u[:, None] < cdfs, axis=1) + 1).astype(float)
        # Aggregate back to selected cells
        sel_sums = np.zeros(len(sel), dtype=float)
        cell_ids = np.repeat(np.arange(len(sel), dtype=int), sel_cnts)
        np.add.at(sel_sums, cell_ids, drawn)
        sel_means = sel_sums / sel_cnts

    si, sj = iu_i[sel], iu_j[sel]
    mean_sim = np.zeros((N_ROCKS, N_ROCKS), dtype=float)
    cnts_mat = np.zeros((N_ROCKS, N_ROCKS), dtype=int)
    mask = np.zeros((N_ROCKS, N_ROCKS), dtype=bool)
    mean_sim[si, sj] = mean_sim[sj, si] = sel_means
    cnts_mat[si, sj] = cnts_mat[sj, si] = sel_cnts
    mask[si, sj] = mask[sj, si] = True

    mds_res = fit_mds.fit_ml_mds(
        mean_sim=mean_sim,
        cnts=cnts_mat,
        mask=mask,
        n_components=fit_mds.N_DIMENSIONS,
        n_init=ctx["n_init"],
        max_iter=ctx["max_iter"],
        mds_seed=seed_base + 7777,
    )
    X_ig = mds_res["X"][:N_IGNEOUS]
    gcm_res = fit_gcm.fit_core_gcm(X_ig, ctx["probs_cat"], ctx["freqs_cat"], ctx["train_idx"], ctx["m_cat"])
    elapsed = time.perf_counter() - t0
    return {
        "source": source,
        "pct_cells": 100.0 * len(sel) / TOTAL_PAIRS,
        "rep": rep,
        "n_cells": int(len(sel)),
        "n_ratings": int(sel_cnts.sum()),
        "stress1_objective": float(mds_res["stress1_objective"]),
        "neg_ln_L": float(gcm_res["neg_ln_L"]),
        "BIC": float(gcm_res["BIC"]),
        "pct_var": float(gcm_res["pct_var"]),
        "pearson_r": float(gcm_res["pearson_r"]),
        "c": float(gcm_res["c"]),
        "gamma": float(gcm_res["gamma"]),
        "eps": float(gcm_res["eps"]),
        "elapsed_sec": elapsed,
    }


def _load_reused_rows() -> list[dict]:
    rows: list[dict] = []

    # 1. Noiseless GPT-4o (encourage middle): already cell-subsampled 10%--100% of 64,620 pairs
    clean_df = pd.read_csv("output/gpt4o_mds_subsampling/gcm/gcm_fits_all.csv")
    clean_sub = clean_df[(clean_df["mds_mode"] == "ml") & (clean_df["gcm_model"] == "core")]
    for r in clean_sub.itertuples():
        rows.append(
            {
                "source": "noiseless_gpt4o",
                "pct_cells": float(r.pct_filled_pairs),
                "rep": int(r.rep),
                "n_cells": int(r.n_filled_pairs),
                "n_ratings": int(r.n_ratings),
                "stress1_objective": float(r.stress1_objective),
                "neg_ln_L": float(r.neg_ln_L),
                "BIC": float(r.BIC),
                "pct_var": float(r.pct_var),
                "pearson_r": float(r.pearson_r),
                "c": float(r.c),
                "gamma": float(r.gamma),
                "eps": float(r.eps),
                "elapsed_sec": 0.0,
            }
        )

    # 2. Human 83.25% (all 53,798 observed cells = 100% human ML-MDS Core GCM)
    hum_df = pd.read_csv("output/human_mds_subsampling/gcm/gcm_fits_all.csv")
    hum_full = hum_df[(hum_df["mds_mode"] == "ml") & (hum_df["gcm_model"] == "core") & (hum_df["pct"] == 100)]
    for r in hum_full.itertuples():
        rows.append(
            {
                "source": "human_cell",
                "pct_cells": float(r.pct_filled_pairs),
                "rep": int(r.rep),
                "n_cells": int(r.n_filled_pairs),
                "n_ratings": int(r.n_ratings),
                "stress1_objective": float(r.stress1_objective),
                "neg_ln_L": float(r.neg_ln_L),
                "BIC": float(r.BIC),
                "pct_var": float(r.pct_var),
                "pearson_r": float(r.pearson_r),
                "c": float(r.c),
                "gamma": float(r.gamma),
                "eps": float(r.eps),
                "elapsed_sec": 0.0,
            }
        )
    return rows


def plot_figure7(fits_df: pd.DataFrame) -> None:
    """Render single-panel %Var Figure 7 on % of complete 360x360 matrix observed."""
    apply_plot_style()
    rng_jitter = np.random.default_rng(123)
    pill = dict(boxstyle="round,pad=0.16", facecolor=SURFACE, edgecolor="none", alpha=0.88)

    series_specs = [
        ("noiseless_gpt4o", GPT4O_COLOR, "Noiseless GPT-4o", "D"),
        ("noisy_gpt4o_cell", METRIC_COLOR, "Noisy GPT-4o", "s"),
        ("human_cell", ML_COLOR, "Human Responses", "o"),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(7.4, 5.2))
    endpoints: list[tuple[float, float, str]] = []

    for src, color, label, marker in series_specs:
        sub = fits_df[fits_df["source"] == src].copy()
        sub["x_bin"] = sub["pct_cells"].round(2)
        grouped = sub.groupby("x_bin")["pct_var"]
        xs = grouped.mean().index.to_numpy(dtype=float)
        means = grouped.mean().to_numpy(dtype=float)
        sds = grouped.std(ddof=1).fillna(0.0).to_numpy(dtype=float)

        # Jittered replicate points
        for x_val, grp in sub.groupby("x_bin"):
            vals = grp["pct_var"].to_numpy(dtype=float)
            jx = float(x_val) + rng_jitter.uniform(-0.75, 0.75, size=len(vals))
            ax.scatter(jx, vals, color=color, alpha=0.30, s=16, edgecolors="none", zorder=2)

        ax.fill_between(xs, means - sds, means + sds, color=color, alpha=0.17, zorder=2.5)
        ax.plot(
            xs,
            means,
            color=color,
            marker=marker,
            markersize=6.2,
            markeredgecolor="white",
            markeredgewidth=1.0,
            linewidth=2.3,
            label=label,
            zorder=4,
        )
        endpoints.append((float(xs[-1]), float(means[-1]), color))

    # Subtle vertical reference line at 83.3% (human observed ceiling)
    ax.axvline(HUMAN_MAX_PCT, color=ML_COLOR, linestyle=":", linewidth=1.2, alpha=0.55, zorder=1.5)

    finish_subsampling_axis(
        ax,
        "% Variance Explained",
        "",
        is_bic=False,
        xlabel="% of Complete 360×360 Matrix Observed",
        xlim=(4, 113),
    )

    # Small 83.3% label at the bottom of the human-ceiling dotted line (just left of the line to stay clear of the legend)
    y_bot = ax.get_ylim()[0]
    ax.text(
        HUMAN_MAX_PCT - 1.2,
        y_bot + 1.4,
        "83.3%",
        ha="right",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=ML_COLOR,
        bbox=pill,
        zorder=5,
    )

    # Annotate endpoints cleanly (nudge top two if close at x=100)
    offsets = [0.0, 0.0, 0.0]
    if abs(endpoints[0][0] - endpoints[1][0]) < 2.0 and abs(endpoints[0][1] - endpoints[1][1]) < 1.8:
        if endpoints[0][1] >= endpoints[1][1]:
            offsets[0], offsets[1] = 6.0, -6.0
        else:
            offsets[0], offsets[1] = -6.0, 6.0

    for idx_e, ((x_end, y_end, color), dy) in enumerate(zip(endpoints, offsets)):
        label_txt = f"{y_end:.1f}%"
        if idx_e == 2:
            ax.annotate(
                label_txt,
                (x_end, y_end),
                textcoords="offset points",
                xytext=(6, -6),
                ha="left",
                va="top",
                fontsize=8.6,
                fontweight="bold",
                color=color,
                bbox=pill,
                zorder=6,
            )
        else:
            ax.annotate(
                label_txt,
                (x_end, y_end),
                textcoords="offset points",
                xytext=(6, dy),
                ha="left",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=color,
                bbox=pill,
                zorder=6,
            )

    ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=1.0,
        facecolor=SURFACE,
        edgecolor=GRID,
        fontsize=9.2,
    )
    fig.tight_layout()
    save_fig(fig, PLOT_STEM)
    MANUSCRIPT_FIG.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PLOT_STEM.with_suffix(".png"), MANUSCRIPT_FIG)
    print(f"Saved Figure 7 -> {PLOT_STEM.with_suffix('.png')} and {MANUSCRIPT_FIG}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--n-reps", type=int, default=10)
    parser.add_argument("--n-init", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--temperature", type=float, default=5.5)
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.replot_only:
        fits_df = pd.read_csv(FITS_CSV)
        plot_figure7(fits_df)
        return

    reused_rows = _load_reused_rows()
    existing_df = pd.read_csv(FITS_CSV) if FITS_CSV.exists() else pd.DataFrame()
    done_keys: set[tuple[str, float, int]] = set()
    all_rows: list[dict] = []

    if not existing_df.empty:
        for r in existing_df.to_dict("records"):
            key = (str(r["source"]), round(float(r["pct_cells"]), 2), int(r["rep"]))
            done_keys.add(key)
            all_rows.append(r)
    for r in reused_rows:
        key = (str(r["source"]), round(float(r["pct_cells"]), 2), int(r["rep"]))
        if key not in done_keys:
            done_keys.add(key)
            all_rows.append(r)

    tasks: list[tuple[str, float, int]] = []
    for pct in HUMAN_CELL_PCTS:
        for rep in range(args.n_reps):
            if ("human_cell", round(float(pct), 2), rep) not in done_keys:
                tasks.append(("human_cell", float(pct), rep))
    for pct in NOISY_CELL_PCTS:
        for rep in range(args.n_reps):
            if ("noisy_gpt4o_cell", round(float(pct), 2), rep) not in done_keys:
                tasks.append(("noisy_gpt4o_cell", float(pct), rep))

    print(f"Cell-based subsampling: {len(all_rows)} cached/reused rows, {len(tasks)} new tasks to run (workers={args.workers})", flush=True)

    if tasks:
        iu_i, iu_j, human_means, human_cnts, obs_mask = _build_human_cell_arrays()
        human_obs_idx = np.where(obs_mask)[0]
        gpt_probs_triu = _build_gpt4o_temp_probs(args.temperature)
        probs_cat, freqs_cat, train_idx, m_cat = fit_gcm.load_categorization_data()

        t_start = time.perf_counter()
        completed = 0
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(
                iu_i,
                iu_j,
                human_means,
                human_cnts,
                human_obs_idx,
                gpt_probs_triu,
                probs_cat,
                freqs_cat,
                train_idx,
                m_cat,
                args.n_init,
                args.max_iter,
            ),
        ) as pool:
            futs = [pool.submit(_run_one_task, t) for t in tasks]
            for fut in as_completed(futs):
                rec = fut.result()
                all_rows.append(rec)
                completed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    elapsed = time.perf_counter() - t_start
                    rate = completed / max(elapsed, 1e-6)
                    rem = (len(tasks) - completed) / max(rate, 1e-6)
                    print(
                        f"  [{completed:3d}/{len(tasks)}] {rec['source']:16s} pct={rec['pct_cells']:5.1f}% rep={rec['rep']} "
                        f"BIC={rec['BIC']:.0f} %Var={rec['pct_var']:.1f}% ({rate:.2f} tasks/s, ~{rem:.0f}s left)",
                        flush=True,
                    )
                    pd.DataFrame(all_rows).to_csv(FITS_CSV, index=False)

    fits_df = pd.DataFrame(all_rows)
    fits_df["pct_bin"] = fits_df["pct_cells"].round(2)
    fits_df = fits_df.sort_values(["source", "pct_bin", "rep"]).drop(columns=["pct_bin"]).reset_index(drop=True)
    fits_df.to_csv(FITS_CSV, index=False)

    summary = (
        fits_df.assign(pct_bin=fits_df["pct_cells"].round(2))
        .groupby(["source", "pct_bin"], as_index=False)
        .agg(
            n_reps=("rep", "count"),
            n_cells=("n_cells", "mean"),
            n_ratings=("n_ratings", "mean"),
            BIC_mean=("BIC", "mean"),
            BIC_sd=("BIC", "std"),
            pct_var_mean=("pct_var", "mean"),
            pct_var_sd=("pct_var", "std"),
        )
    )
    summary.to_csv(SUMMARY_CSV, index=False)
    print("\n=== Summary by Source & % of Complete 360x360 Matrix ===")
    for _, r in summary.iterrows():
        print(
            f"  {r['source']:18s} | {r['pct_bin']:6.2f}% ({r['n_cells']:6.0f} cells, {r['n_ratings']:7.0f} ratings) | "
            f"BIC={r['BIC_mean']:8.1f} +- {r['BIC_sd']:6.1f} | %Var={r['pct_var_mean']:5.2f}% +- {r['pct_var_sd']:4.2f}%"
        )

    plot_figure7(fits_df)


if __name__ == "__main__":
    main()
