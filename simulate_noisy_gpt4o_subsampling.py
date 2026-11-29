"""Simulate human-level trial noise in GPT-4o (encourage_middle) via temperature-scaled
logprob sampling (T = 5.5, matching human single-trial SNR ~ 0.63) on the exact 117,645
trial pairs of the 253 human subjects, then run 10%-100% subsampling, 8D ML-MDS &
metric-initialized Nonmetric SMACOF (rotated onto 7 normative dims), GCM fits, and plots.

Usage:
    python simulate_noisy_gpt4o_subsampling.py [--temperature 5.5] [--n-init 5] [--n-jobs -1]
    python simulate_noisy_gpt4o_subsampling.py --replot-only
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
import gzip
import json
import time
from pathlib import Path

from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

import fit_subsampled_gcm as fsg
import subsample_human_mds as shm
from make_jev_plots import GRID, SURFACE, TEXT_PRIMARY

RAW_JSONL_GZ = Path("output/encourage_middle_360/raw_responses.jsonl.gz")
SIM_CSV = Path("output/encourage_middle_360/similarities.csv")
DEFAULT_OUTPUT_DIR = Path("output/gpt4o_noisy_T5.5_subsampling")
HUMAN_DIR = Path("output/human_mds_subsampling")
GPT4O_CLEAN_DIR = Path("output/gpt4o_mds_subsampling")

VALID_DIGITS = {str(d): d for d in range(1, 10)}

# Colors
CLEAN_ML_COLOR = "#7C3AED"     # Purple
NOISY_ML_COLOR = "#2563EB"     # Blue
NOISY_NM_COLOR = "#0D9488"     # Teal
HUMAN_ML_COLOR = "#DC2626"     # Red
HUMAN_NM_COLOR = "#D97706"     # Amber


def load_logprob_distributions(
    raw_jsonl_gz: Path,
    sim_csv: Path,
    rock_ids: list[str],
    temperature: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build (360, 360, 9) temperature-scaled probability table aligned to canonical rock_ids."""
    n = len(rock_ids)
    idx_map = {rid: i for i, rid in enumerate(rock_ids)}
    sim_df = pd.read_csv(sim_csv)
    n_pairs = n * (n - 1) // 2
    if len(sim_df) != n_pairs:
        raise ValueError(f"Expected {n_pairs} rows in {sim_csv}, got {len(sim_df)}")

    lps_by_idx = np.full((n_pairs, 9), -50.0, dtype=float)
    with gzip.open(raw_jsonl_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec_idx = int(rec["index"])
            for entry in rec["response"]["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
                tok = entry["token"]
                if tok in VALID_DIGITS:
                    d = VALID_DIGITS[tok] - 1
                    lp = float(entry["logprob"])
                    if lp > lps_by_idx[rec_idx, d]:
                        lps_by_idx[rec_idx, d] = lp

    scaled = lps_by_idx / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)

    vals = np.arange(1, 10, dtype=float)
    mu = probs @ vals
    var_w = (probs @ (vals ** 2)) - mu ** 2
    within_sd = float(np.sqrt(np.mean(var_w)))
    between_sd = float(np.std(mu, ddof=1))
    stats = {
        "temperature": float(temperature),
        "within_sd": within_sd,
        "between_sd": between_sd,
        "snr": between_sd / within_sd,
        "mean_rating": float(mu.mean()),
    }

    r1 = sim_df["Rock1"].map(idx_map).to_numpy(dtype=int)
    r2 = sim_df["Rock2"].map(idx_map).to_numpy(dtype=int)
    pair_idx = sim_df["index"].to_numpy(dtype=int)
    a = np.minimum(r1, r2)
    b = np.maximum(r1, r2)

    # Map canonical pair key (a * 360 + b) -> row in probs
    probs_flat = np.zeros((n * n, 9), dtype=float)
    probs_flat[a * n + b] = probs[pair_idx]
    probs_flat[b * n + a] = probs[pair_idx]
    return probs_flat, stats


def simulate_human_matched_trials(
    human_trials: np.ndarray,
    probs_flat: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Draw 117,645 integer ratings from P_T(r | i, j) on the exact human trial pairs."""
    rng = np.random.default_rng(seed)
    rock_a = human_trials[:, 0].astype(int)
    rock_b = human_trials[:, 1].astype(int)
    keys = rock_a * shm.N_ROCKS + rock_b

    p_trials = probs_flat[keys]  # (117645, 9)
    cdf = np.cumsum(p_trials, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(len(keys))[:, None]
    drawn_ratings = (np.argmax(u < cdf, axis=1) + 1).astype(float)

    sim_trials = np.column_stack([rock_a, rock_b, drawn_ratings])

    # Compute empirical pooled within-pair SD on pairs with n >= 2
    order = np.argsort(keys)
    k_s = keys[order]
    r_s = drawn_ratings[order]
    _, idx, cnts = np.unique(k_s, return_index=True, return_counts=True)
    vars_emp = [np.var(r_s[s : s + c], ddof=1) for s, c in zip(idx, cnts) if c >= 2]
    emp_within_sd = float(np.sqrt(np.mean(vars_emp)))
    emp_total_var = float(np.var(drawn_ratings, ddof=1))
    emp_between_sd = float(np.sqrt(max(emp_total_var - float(np.mean(vars_emp)), 0.0)))
    emp_stats = {
        "n_trials": int(len(sim_trials)),
        "emp_within_sd": emp_within_sd,
        "emp_between_sd": emp_between_sd,
        "emp_snr": emp_between_sd / emp_within_sd if emp_within_sd > 0 else 0.0,
        "emp_mean": float(drawn_ratings.mean()),
        "emp_total_sd": float(np.std(drawn_ratings, ddof=1)),
    }
    return sim_trials, emp_stats


def run_single_pair(
    pct: int,
    rep: int,
    sim_trials: np.ndarray,
    rock_ids: list[str],
    ratings_arr: np.ndarray,
    target_8d: np.ndarray,
    pub_human_pdist: np.ndarray,
    output_dir: Path,
    base_seed: int,
    n_init: int,
    max_iter: int,
    eps: float,
    modes: tuple[str, ...],
    force: bool,
) -> list[dict]:
    """Run ML-MDS and/or metric-initialized Nonmetric SMACOF for one (pct, rep) subsample."""
    sample_seed = shm.make_seed(base_seed, pct, rep)
    sub = None
    out_rows: list[dict] = []

    for mode in modes:
        mode_dir = output_dir / mode
        mds_path = mode_dir / "mds_solutions" / f"mds_pct{pct:03d}_rep{rep:02d}.csv"
        meta_path = mode_dir / "meta" / f"meta_pct{pct:03d}_rep{rep:02d}.json"

        if not force and mds_path.exists() and meta_path.exists():
            out_rows.append(json.loads(meta_path.read_text(encoding="utf-8")))
            continue

        if sub is None:
            sub = shm.subsample_similarity_matrix(sim_trials, pct=pct, sample_seed=sample_seed)

        mds_seed = shm.make_seed(base_seed, shm.MODE_IDS[mode], pct, rep)
        t0 = time.perf_counter()

        if mode == "ml":
            res = shm.fit_ml_mds(
                mean_sim=sub["mean_sim"],
                cnts=sub["cnts"],
                mask=sub["mask"],
                n_components=shm.N_DIMENSIONS,
                n_init=n_init,
                max_iter=max_iter,
                mds_seed=mds_seed,
            )
        elif mode == "nonmetric":
            metric_seed = shm.make_seed(base_seed, shm.MODE_IDS["metric"], pct, rep)
            metric_res = shm.fit_weighted_smacof(
                mean_sim=sub["mean_sim"],
                mask=sub["mask"],
                mode="metric",
                n_components=shm.N_DIMENSIONS,
                n_init=n_init,
                max_iter=max_iter,
                eps=eps,
                mds_seed=metric_seed,
            )
            res = shm.fit_weighted_smacof(
                mean_sim=sub["mean_sim"],
                mask=sub["mask"],
                mode="nonmetric",
                n_components=shm.N_DIMENSIONS,
                n_init=1,
                max_iter=max_iter,
                eps=eps,
                metric_warmup=0,
                mds_seed=mds_seed,
                init_X=metric_res["X"],
            )
        else:
            raise ValueError(f"Unsupported mode={mode}")

        elapsed = time.perf_counter() - t0
        rotated = shm.rotate_orthogonal_procrustes(res["X"], target_8d)
        out_df = pd.DataFrame(rotated, index=rock_ids, columns=[f"Dim {d + 1}" for d in range(shm.N_DIMENSIONS)])
        shm.atomic_write_dataframe(out_df, mds_path, index_label="Rock")

        dist_r_pub = float(np.corrcoef(pdist(rotated), pub_human_pdist)[0, 1])
        dim_corrs = {
            col: float(np.corrcoef(rotated[:, d], ratings_arr[:, d])[0, 1])
            for d, col in enumerate(shm.DIM_SUMMARY_COLS)
        }
        meta = {
            "mds_mode": mode,
            "pct": int(pct),
            "rep": int(rep),
            "sample_seed": int(sample_seed),
            "n_ratings": int(sub["n_ratings"]),
            "n_filled_pairs": int(sub["n_filled_pairs"]),
            "pct_filled_pairs": float(sub["pct_filled_pairs"]),
            "min_row_degree": int(sub["min_row_degree"]),
            "is_connected": bool(sub["is_connected"]),
            "resample_attempts": int(sub["resample_attempts"]),
            "n_init": int(n_init if mode == "ml" else 1),
            "best_init": int(res["best_init"]),
            "n_iter": int(res["n_iter"]),
            "stress1_objective": float(res["stress1_objective"]),
            "stress1_metric": float(res["stress1_metric"]),
            "stress1_nonmetric_primary": float(res["stress1_nonmetric_primary"]),
            "dist_r_vs_published_human": dist_r_pub,
            **dim_corrs,
            "mean_r_dims1_6": float(np.mean([dim_corrs[c] for c in shm.DIM_SUMMARY_COLS[:6]])),
            "mean_r_dims1_7": float(np.mean(list(dim_corrs.values()))),
            "elapsed_sec": float(elapsed),
            "mds_file": mds_path.as_posix(),
        }
        shm.atomic_write_text(meta_path, json.dumps(meta, indent=2))
        out_rows.append(meta)

    return out_rows


def plot_ml_3way(
    clean_df: pd.DataFrame,
    noisy_df: pd.DataFrame,
    human_df: pd.DataFrame,
    gcm_model: str,
    title_prefix: str,
    temperature: float,
    out_stem: Path,
) -> None:
    """2-panel (BIC, %Var) ML-MDS comparison: Clean GPT-4o vs. Noisy GPT-4o (T=5.5) vs. Human."""
    rng_jitter = np.random.default_rng(123)
    pill = dict(boxstyle="round,pad=0.16", facecolor=SURFACE, edgecolor="none", alpha=0.88)

    c_ml = clean_df[(clean_df["gcm_model"] == gcm_model) & (clean_df["mds_mode"] == "ml")]
    n_ml = noisy_df[(noisy_df["gcm_model"] == gcm_model) & (noisy_df["mds_mode"] == "ml")]
    h_ml = human_df[(human_df["gcm_model"] == gcm_model) & (human_df["mds_mode"] == "ml")]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7))
    for ax, (col, ylabel, is_k, title) in zip(
        axes,
        [
            ("BIC", "BIC (lower is better)", True, f"A. {title_prefix} BIC (ML-MDS)"),
            ("pct_var", "% Variance Accounted For (higher is better)", False, f"B. {title_prefix} %Var (ML-MDS)"),
        ],
    ):
        fsg._plot_curve(ax, c_ml, col, CLEAN_ML_COLOR, "GPT-4o encourage (noiseless weighted avg, ML-MDS)", rng_jitter, marker="D")
        fsg._plot_curve(ax, n_ml, col, NOISY_ML_COLOR, f"GPT-4o encourage (noisy T={temperature:.1f}, human trials, ML-MDS)", rng_jitter, marker="s")
        fsg._plot_curve(ax, h_ml, col, HUMAN_ML_COLOR, "Human (117,645 trials, ML-MDS)", rng_jitter, marker="o")

        fsg._finish_axis(ax, ylabel, title, is_bic=is_k)
        ax.set_xlabel("% of Similarity Data", fontsize=10)

        for sub_df, c_col, dy_bic, dy_pv in [
            (c_ml, CLEAN_ML_COLOR, -13, 8),
            (n_ml, NOISY_ML_COLOR, 9, -15),
            (h_ml, HUMAN_ML_COLOR, 9, -15),
        ]:
            m100 = float(sub_df.loc[sub_df["pct"] == 100, col].mean())
            fmt100 = f"{m100:,.0f}" if col != "pct_var" else f"{m100:.1f}%"
            ax.annotate(
                fmt100, (100, m100), textcoords="offset points",
                xytext=(-2, dy_bic if col != "pct_var" else dy_pv), ha="right",
                fontsize=8.5, fontweight="bold", color=c_col, bbox=pill, zorder=6,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f"{title_prefix} (ML-MDS, 7-Dim Rotated): Effect of Injecting Human-Matched Noise (T={temperature:.1f}) & Sparsity into GPT-4o",
        x=0.01, ha="left", fontsize=12.4, fontweight="bold", color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 0.94))
    fsg.save_fig(fig, out_stem)


def plot_noisy_vs_human_4way(
    noisy_df: pd.DataFrame,
    human_df: pd.DataFrame,
    gcm_model: str,
    title_prefix: str,
    temperature: float,
    out_stem: Path,
) -> None:
    """2-panel (BIC, %Var) overlay: Noisy GPT-4o (ML & Nonmetric) vs. Human (ML & Nonmetric)."""
    rng_jitter = np.random.default_rng(456)
    pill = dict(boxstyle="round,pad=0.16", facecolor=SURFACE, edgecolor="none", alpha=0.88)

    n_sub = noisy_df[noisy_df["gcm_model"] == gcm_model]
    h_sub = human_df[human_df["gcm_model"] == gcm_model]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    for ax, (col, ylabel, is_k, title) in zip(
        axes,
        [
            ("BIC", "BIC (lower is better)", True, f"A. {title_prefix} BIC"),
            ("pct_var", "% Variance Accounted For (higher is better)", False, f"B. {title_prefix} %Var"),
        ],
    ):
        fsg._plot_curve(ax, n_sub[n_sub["mds_mode"] == "ml"], col, NOISY_ML_COLOR, f"Noisy GPT-4o (T={temperature:.1f}, ML-MDS)", rng_jitter, marker="D")
        fsg._plot_curve(ax, n_sub[n_sub["mds_mode"] == "nonmetric"], col, NOISY_NM_COLOR, f"Noisy GPT-4o (T={temperature:.1f}, Nonmetric SMACOF)", rng_jitter, marker="s")
        fsg._plot_curve(ax, h_sub[h_sub["mds_mode"] == "ml"], col, HUMAN_ML_COLOR, "Human (ML-MDS)", rng_jitter, marker="o")
        fsg._plot_curve(ax, h_sub[h_sub["mds_mode"] == "nonmetric"], col, HUMAN_NM_COLOR, "Human (Nonmetric SMACOF)", rng_jitter, marker="^")

        fsg._finish_axis(ax, ylabel, title, is_bic=is_k)
        ax.set_xlim(4, 115)
        ax.set_xlabel("% of Trials (117,645 total)", fontsize=10)

        for sub_df, c_col in [
            (n_sub[n_sub["mds_mode"] == "ml"], NOISY_ML_COLOR),
            (n_sub[n_sub["mds_mode"] == "nonmetric"], NOISY_NM_COLOR),
            (h_sub[h_sub["mds_mode"] == "ml"], HUMAN_ML_COLOR),
            (h_sub[h_sub["mds_mode"] == "nonmetric"], HUMAN_NM_COLOR),
        ]:
            m100 = float(sub_df.loc[sub_df["pct"] == 100, col].mean())
            fmt100 = f"{m100:,.0f}" if col != "pct_var" else f"{m100:.1f}%"
            ax.annotate(
                fmt100, (100, m100), textcoords="offset points",
                xytext=(6, 0), ha="left", va="center",
                fontsize=8.3, fontweight="bold", color=c_col, bbox=pill, zorder=6,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f"{title_prefix}: Noisy GPT-4o (T={temperature:.1f}, Human Trial Counts) vs. Human (ML-MDS & Nonmetric, 7-Dim Rotated)",
        x=0.01, ha="left", fontsize=12.6, fontweight="bold", color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    fsg.save_fig(fig, out_stem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--temperature", type=float, default=5.5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pcts", type=int, nargs="+", default=list(range(10, 101, 10)))
    parser.add_argument("--n-reps", type=int, default=10)
    parser.add_argument("--n-init", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--replot-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gcm_dir = args.output_dir / "gcm"
    plots_dir = gcm_dir / "plots"
    fits_csv = gcm_dir / "gcm_fits_all.csv"
    summary_csv = gcm_dir / "gcm_summary_by_pct.csv"

    if args.replot_only:
        noisy_fits = pd.read_csv(fits_csv)
    else:
        rock_ids, ratings_df, target_8d = shm.load_rock_table(shm.ROCKS_TABLE_PATH)
        ratings_arr = ratings_df.to_numpy(dtype=float)
        pub_human_pdist = pdist(np.loadtxt(shm.PUBLISHED_HUMAN_MDS_PATH))

        trials_npy = args.output_dir / "simulated_trials.npy"
        if not args.force and trials_npy.exists():
            sim_trials = np.load(trials_npy)
            print(f"Loaded existing simulated trials ({len(sim_trials):,}) from {trials_npy}", flush=True)
        else:
            print(f"Building temperature-scaled logprob distributions (T={args.temperature:.2f})...", flush=True)
            probs_flat, lp_stats = load_logprob_distributions(RAW_JSONL_GZ, SIM_CSV, rock_ids, args.temperature)
            print(
                f"  Theoretical T={lp_stats['temperature']:.2f}: within_sd={lp_stats['within_sd']:.3f}, "
                f"between_sd={lp_stats['between_sd']:.3f}, SNR={lp_stats['snr']:.3f}, mean={lp_stats['mean_rating']:.3f}",
                flush=True,
            )
            human_trials = shm.load_human_trials(shm.SIMILARITY_DATA_DIR)
            sim_trials, emp_stats = simulate_human_matched_trials(human_trials, probs_flat, seed=args.seed)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            np.save(trials_npy, sim_trials)
            shm.atomic_write_text(
                args.output_dir / "simulation_stats.json",
                json.dumps({"theoretical": lp_stats, "empirical": emp_stats}, indent=2),
            )
            print(
                f"  Simulated {emp_stats['n_trials']:,} trials -> {trials_npy} | "
                f"emp_within_sd={emp_stats['emp_within_sd']:.3f}, emp_between_sd={emp_stats['emp_between_sd']:.3f}, "
                f"emp_SNR={emp_stats['emp_snr']:.3f}, emp_mean={emp_stats['emp_mean']:.3f}",
                flush=True,
            )

        modes = ("ml", "nonmetric")
        tasks = [(pct, rep) for pct in sorted(args.pcts) for rep in range(args.n_reps)]
        print(
            f"Fitting {len(tasks)} (pct, rep) x {modes} noisy GPT-4o 8D MDS solutions "
            f"(n_init={args.n_init}, max_iter={args.max_iter}, n_jobs={args.n_jobs})...",
            flush=True,
        )
        t0 = time.perf_counter()
        results = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(run_single_pair)(
                pct=pct,
                rep=rep,
                sim_trials=sim_trials,
                rock_ids=rock_ids,
                ratings_arr=ratings_arr,
                target_8d=target_8d,
                pub_human_pdist=pub_human_pdist,
                output_dir=args.output_dir,
                base_seed=args.seed,
                n_init=args.n_init,
                max_iter=args.max_iter,
                eps=args.eps,
                modes=modes,
                force=args.force,
            )
            for pct, rep in tasks
        )
        t_mds = time.perf_counter() - t0
        all_rows = [row for batch in results for row in batch]
        combined = (
            pd.DataFrame(all_rows)[shm.SUMMARY_COLUMNS]
            .sort_values(["mds_mode", "pct", "rep"])
            .reset_index(drop=True)
        )
        shm.atomic_write_dataframe(combined, args.output_dir / "summary_all.csv", index=False)
        for mode, grp in combined.groupby("mds_mode"):
            shm.atomic_write_dataframe(
                grp.sort_values(["pct", "rep"]).reset_index(drop=True),
                args.output_dir / mode / "summary.csv",
                index=False,
            )
        print(f"Completed {len(all_rows)} noisy GPT-4o MDS fits in {t_mds:.1f}s", flush=True)

        # Fit 400 GCMs
        probs, freqs, train_idx, m_cat = fsg.load_categorization_data()
        expected_rock_ids = fsg.load_igneous_rock_ids()
        print(f"Fitting Core & Weighted 8D GCMs across {len(combined)} noisy GPT-4o MDS solutions...", flush=True)
        t_g0 = time.perf_counter()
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
            for row in combined.itertuples(index=False)
        )
        t_gcm = time.perf_counter() - t_g0
        noisy_fits = (
            pd.DataFrame([r for pair in rows_nested for r in pair])
            .sort_values(["gcm_model", "mds_mode", "pct", "rep"])
            .reset_index(drop=True)
        )
        gcm_dir.mkdir(parents=True, exist_ok=True)
        noisy_fits.to_csv(fits_csv, index=False)
        agg = fsg.format_summary_table(noisy_fits)
        agg.to_csv(summary_csv, index=False)
        print(f"Completed {len(noisy_fits)} GCM fits in {t_gcm:.1f}s -> {fits_csv}", flush=True)
        print("\n=== Noisy GPT-4o (T=5.5, Human Trial Structure) GCM Summary by % ===")
        print(
            agg[["gcm_model", "mds_mode", "pct", "BIC_mean", "BIC_sd", "pct_var_mean", "pct_var_sd"]]
            .round({"BIC_mean": 1, "BIC_sd": 1, "pct_var_mean": 2, "pct_var_sd": 2})
            .to_string(index=False)
        )

    clean_fits = pd.read_csv(GPT4O_CLEAN_DIR / "gcm" / "gcm_fits_all.csv")
    human_fits = pd.read_csv(HUMAN_DIR / "gcm" / "gcm_fits_all.csv")

    plot_ml_3way(clean_fits, noisy_fits, human_fits, "core", "Core GCM (8D, P = 3)", args.temperature, plots_dir / "gcm_core_ml_3way")
    plot_ml_3way(clean_fits, noisy_fits, human_fits, "weighted8d", "Weighted 8D GCM (P = 10)", args.temperature, plots_dir / "gcm_weighted8d_ml_3way")
    plot_noisy_vs_human_4way(noisy_fits, human_fits, "core", "Core GCM (8D, P = 3)", args.temperature, plots_dir / "gcm_core_noisy_gpt4o_vs_human")
    plot_noisy_vs_human_4way(noisy_fits, human_fits, "weighted8d", "Weighted 8D GCM (P = 10)", args.temperature, plots_dir / "gcm_weighted8d_noisy_gpt4o_vs_human")
    print(f"\nSaved 4 2-panel plot pairs (PNG + PDF) to {plots_dir}")


if __name__ == "__main__":
    main()
