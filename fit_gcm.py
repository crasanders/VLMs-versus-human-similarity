"""Unified GCM fitting, benchmarking, and subsampling plots for the 120-rock Igneous coverage task.

Provides library functions for Core (P=3), Weighted 8D (P=10), and Supplementary 13D (P=15)
GCMs plus CLI subcommands:
    python fit_gcm.py subsample --source human|gpt4o|gpt4o-noisy [--replot-only]
    python fit_gcm.py benchmarks
    python fit_gcm.py supplementary [--n-restarts 15]
"""

from __future__ import annotations

from rocklib import pin_blas_threads

pin_blas_threads()

import argparse
import time
from pathlib import Path

from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fit_mds import rotate_orthogonal_procrustes
from rocklib.loaders import (
    N_CATEGORIES,
    N_IGNEOUS,
    PROB_FILE,
    PUBLISHED_HUMAN_MDS_PATH,
    TRAIN_FILE,
    load_igneous_rock_ids,
    load_mds_coords,
    load_supplementary_120,
)
from rocklib.plotting import (
    CLIP_COLOR,
    GPT4O_COLOR,
    GRID,
    HUMAN_COLOR,
    LLAMA_COLOR,
    METRIC_COLOR,
    ML_COLOR,
    NONMETRIC_COLOR,
    QWEN_COLOR,
    SURFACE,
    TEXT_PRIMARY,
    WEIGHTED_COLOR,
    apply_plot_style,
    finish_subsampling_axis,
    plot_subsampling_curve,
    save_fig,
)

N_DIMENSIONS = 8
N_SUPP = 5
N_TOTAL_SUPP_DIMS = N_DIMENSIONS + N_SUPP  # 13
N_PARAMS_SUPP = 15  # 12 free attention weights + c + gamma + eps
TRIALS_PER_SUBJECT = 3

HUMAN_SUBSAMPLING_DIR = Path("output/human_mds_subsampling")
GPT4O_SUBSAMPLING_DIR = Path("output/gpt4o_mds_subsampling")

GPT4O_ENCOURAGE_MDS_PATH = Path("data/MDS Solutions/rotated_encourage_8d_onto_norm7.txt")
GPT4O_BASELINE_MDS_PATH = Path("data/MDS Solutions/rotated_baseline_8d_onto_norm7.txt")
GPT4O_ENCOURAGE_ARGMAX_INT_MDS_PATH = Path("data/MDS Solutions/nonmetric_argmax_int_encourage_8d_rotated.txt")
GPT4O_BASELINE_ARGMAX_INT_MDS_PATH = Path("data/MDS Solutions/nonmetric_argmax_int_baseline_8d_rotated.txt")
GPT4O_ENCOURAGE_ARGMAX_INT_ML_MDS_PATH = Path("data/MDS Solutions/ml_argmax_int_encourage_8d_rotated.txt")
GPT4O_BASELINE_ARGMAX_INT_ML_MDS_PATH = Path("data/MDS Solutions/ml_argmax_int_baseline_8d_rotated.txt")
HUMAN_100_NONMETRIC_BEST_MDS_PATH = HUMAN_SUBSAMPLING_DIR / "nonmetric/mds_solutions/mds_pct100_rep00.csv"
HUMAN_100_ML_MDS_PATH = HUMAN_SUBSAMPLING_DIR / "ml/mds_solutions/mds_pct100_rep00.csv"
GPT4O_ENCOURAGE_ML_MDS_PATH = Path("data/MDS Solutions/ml_encourage_8d_rotated.txt")
GPT4O_BASELINE_ML_MDS_PATH = Path("data/MDS Solutions/ml_baseline_8d_rotated.txt")
LLAMA4_ML_MDS_PATH = Path("data/MDS Solutions/ml_llama4_scout_8d_rotated.txt")
QWEN72B_ML_MDS_PATH = Path("data/MDS Solutions/ml_qwen25vl_72b_8d_rotated.txt")
GEMMA27B_ML_MDS_PATH = Path("data/MDS Solutions/ml_gemma3_27b_8d_rotated.txt")
CLIP_EVA_ML_MDS_PATH = Path("data/MDS Solutions/ml_clip_eva02_e14_plus_8d_rotated.txt")
RESNET50_ML_MDS_PATH = Path("data/MDS Solutions/ml_resnet50_8d_rotated.txt")

TABLE2_CORE_BENCHMARKS = [
    {"model": "Human MDS (paper Table 2)", "neg_ln_L": 14559.2, "BIC": 29146.9, "pct_var": 83.5},
    {"model": "GPT-4o (encourage middle)", "neg_ln_L": 13552.8, "BIC": 27134.3, "pct_var": 89.5},
    {"model": "GPT-4o (baseline)", "neg_ln_L": 13621.2, "BIC": 27271.0, "pct_var": 89.1},
    {"model": "Llama-4-Scout-109B/17B", "neg_ln_L": 14096.4, "BIC": 28221.3, "pct_var": 86.0},
    {"model": "Qwen2.5-VL-72B", "neg_ln_L": 15590.0, "BIC": 31208.5, "pct_var": 75.7},
    {"model": "Gemma-3-27B", "neg_ln_L": 16029.8, "BIC": 32088.1, "pct_var": 74.4},
    {"model": "CLIP (EVA02-E/14-plus)", "neg_ln_L": 16381.5, "BIC": 32791.5, "pct_var": 72.9},
]


def load_categorization_data(
    prob_path: Path = PROB_FILE,
    train_path: Path = TRAIN_FILE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load 120x10 classification probabilities/frequencies and 30 training exemplars."""
    prob_raw = np.loadtxt(prob_path)
    if prob_raw.shape != (N_IGNEOUS, 2 + N_CATEGORIES):
        raise ValueError(f"Expected shape {(N_IGNEOUS, 2 + N_CATEGORIES)} in {prob_path}, got {prob_raw.shape}")
    probs = prob_raw[:, 2:].astype(float)

    with train_path.open("r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    n_subj = int(lines[0])
    train_idx = np.array([int(tok) for tok in lines[2].split()], dtype=int) - 1
    train_cats = np.array([int(tok) for tok in lines[3].split()], dtype=int) - 1

    n_per_rock = TRIALS_PER_SUBJECT * n_subj
    freqs = np.rint(probs * n_per_rock).astype(int)
    if not np.all(freqs.sum(axis=1) == n_per_rock):
        raise ValueError("Reconstructed frequencies do not sum to 3 * n_subj per rock")

    m_cat = np.zeros((len(train_idx), N_CATEGORIES), dtype=float)
    m_cat[np.arange(len(train_idx)), train_cats] = 1.0
    return probs, freqs, train_idx, m_cat


def gcm_probabilities(dist_mat: np.ndarray, m_cat: np.ndarray, gamma: float, eps: float) -> np.ndarray:
    """Compute GCM response probabilities P(J | i) from scaled distances."""
    sim = np.exp(-dist_mat)
    cat_sim = sim @ m_cat
    log_cs = gamma * np.log(np.maximum(cat_sim, 1e-300))
    log_cs -= log_cs.max(axis=1, keepdims=True)
    weights = np.exp(log_cs)
    probs_pred = (1.0 - eps) * (weights / weights.sum(axis=1, keepdims=True)) + eps / N_CATEGORIES
    return np.clip(probs_pred, 1e-15, 1.0)


def compute_gcm_metrics(
    pred_probs: np.ndarray,
    obs_probs: np.ndarray,
    obs_freqs: np.ndarray,
    n_params: int,
) -> dict[str, float]:
    """Compute -ln L, BIC, %Var, Pearson r, and RMSE for a fitted GCM."""
    neg_ll = -float(np.sum(obs_freqs * np.log(pred_probs)))
    bic = 2.0 * neg_ll + float(n_params) * float(np.log(float(obs_freqs.sum())))
    sse = float(np.sum((pred_probs - obs_probs) ** 2))
    sst = float(np.sum((obs_probs - obs_probs.mean()) ** 2))
    return {
        "neg_ln_L": neg_ll,
        "BIC": bic,
        "pct_var": 100.0 * (1.0 - sse / sst),
        "pearson_r": float(np.corrcoef(pred_probs.ravel(), obs_probs.ravel())[0, 1]),
        "rmse": float(np.sqrt(np.mean((pred_probs - obs_probs) ** 2))),
    }


def fit_core_gcm(
    coords_120: np.ndarray,
    obs_probs: np.ndarray,
    obs_freqs: np.ndarray,
    train_idx: np.ndarray,
    m_cat: np.ndarray,
) -> dict[str, float]:
    """Fit Core GCM (P=3: c, gamma, eps) using unweighted 8D Euclidean distances."""
    dist_raw = np.sqrt(np.sum((coords_120[:, None, :] - coords_120[train_idx][None, :, :]) ** 2, axis=-1))
    d_scale = float(np.mean(dist_raw[dist_raw > 0]))
    dist_norm = dist_raw / d_scale

    def objective(theta: np.ndarray) -> float:
        c_norm, gamma, eps = theta
        if c_norm <= 0.0 or gamma <= 0.0 or not (0.0 <= eps <= 1.0):
            return 1e12
        return -float(np.sum(obs_freqs * np.log(gcm_probabilities(c_norm * dist_norm, m_cat, gamma, eps))))

    starts = [np.array([c0, g0, 0.02], dtype=float) for c0 in (1.0, 4.0, 10.0) for g0 in (0.5, 2.0, 5.0)]
    bounds = [(1e-4, 100.0), (1e-3, 50.0), (0.0, 0.99)]
    best_x, best_fun = None, np.inf
    for x0 in starts:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-12, "maxiter": 1000})
        if res.fun < best_fun:
            best_fun, best_x = float(res.fun), res.x.copy()
    assert best_x is not None
    res_nm = minimize(objective, best_x, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 5000})
    if res_nm.fun < best_fun:
        best_x = res_nm.x.copy()

    c_norm, gamma, eps = float(best_x[0]), float(best_x[1]), float(best_x[2])
    metrics = compute_gcm_metrics(gcm_probabilities(c_norm * dist_norm, m_cat, gamma, eps), obs_probs, obs_freqs, n_params=3)
    return {
        "gcm_model": "core",
        "n_params": 3,
        **metrics,
        # Parameterize Core GCM with equal weights w_m = 1/D (sum_m w_m = 1) so c is on the
        # exact same scale as Weighted 8D GCM: c_core * sqrt(sum_m (1/D) * dx^2) = (c_norm/d_scale) * dist_raw
        "c": float(np.sqrt(N_DIMENSIONS)) * c_norm / d_scale,
        "c_norm": c_norm,
        "d_scale": d_scale,
        "gamma": gamma,
        "eps": eps,
        **{f"w{d + 1}": 1.0 / N_DIMENSIONS for d in range(N_DIMENSIONS)},
    }


def fit_weighted_8d_gcm(
    coords_120: np.ndarray,
    obs_probs: np.ndarray,
    obs_freqs: np.ndarray,
    train_idx: np.ndarray,
    m_cat: np.ndarray,
    core_fit: dict[str, float],
    seed: int = 0,
) -> dict[str, float]:
    """Fit Weighted 8D GCM (P=10: c, w1..w8 summing to 1, gamma, eps), seeded from Core GCM."""
    diff_sq = (coords_120[:, None, :] - coords_120[train_idx][None, :, :]) ** 2
    dist_raw = np.sqrt(np.sum(diff_sq, axis=-1))
    d_scale = float(np.mean(dist_raw[dist_raw > 0]))
    diff_sq_norm = diff_sq / (d_scale ** 2)

    def objective(theta: np.ndarray) -> float:
        a = theta[:N_DIMENSIONS]
        gamma = float(theta[N_DIMENSIONS])
        eps = float(theta[N_DIMENSIONS + 1])
        if np.any(a < 0.0) or gamma <= 1e-4 or not (0.0 <= eps <= 0.99):
            return 1e12
        dist_scaled = np.sqrt(np.maximum(np.tensordot(diff_sq_norm, a, axes=([-1], [0])), 0.0))
        pred = gcm_probabilities(dist_scaled, m_cat, gamma, eps)
        return -float(np.sum(obs_freqs * np.log(pred)))

    a_core = float(np.clip(core_fit["c_norm"] ** 2, 0.0, 1000.0))
    starts = [
        np.array([a_core] * N_DIMENSIONS + [float(np.clip(core_fit["gamma"], 1e-3, 50.0)), float(np.clip(core_fit["eps"], 0.0, 0.99))]),
        np.array([1.0] * N_DIMENSIONS + [2.0, 0.02]),
        np.array([5.0] * N_DIMENSIONS + [2.0, 0.02]),
    ]
    rng = np.random.default_rng(seed)
    for _ in range(5):
        starts.append(np.concatenate([rng.uniform(0.5, 15.0, size=N_DIMENSIONS), [rng.uniform(0.5, 5.0), rng.uniform(0.005, 0.08)]]))

    bounds = [(0.0, 10000.0)] * N_DIMENSIONS + [(1e-3, 50.0), (0.0, 0.99)]
    best_x, best_fun = None, np.inf
    for x0 in starts:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-12, "maxiter": 1000})
        if res.fun < best_fun:
            best_fun, best_x = float(res.fun), res.x.copy()
    assert best_x is not None
    res_nm = minimize(objective, best_x, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 8000})
    if res_nm.fun < best_fun:
        best_fun, best_x = float(res_nm.fun), res_nm.x.copy()

    a_opt = np.clip(best_x[:N_DIMENSIONS], 0.0, None)
    gamma, eps = float(best_x[N_DIMENSIONS]), float(best_x[N_DIMENSIONS + 1])
    dist_scaled = np.sqrt(np.maximum(np.tensordot(diff_sq_norm, a_opt, axes=([-1], [0])), 0.0))
    metrics = compute_gcm_metrics(gcm_probabilities(dist_scaled, m_cat, gamma, eps), obs_probs, obs_freqs, n_params=10)
    if metrics["neg_ln_L"] > core_fit["neg_ln_L"] + 1e-3:
        raise AssertionError("Weighted 8D GCM failed nesting invariant vs. Core GCM")

    a_sum = float(a_opt.sum())
    weights = a_opt / a_sum if a_sum > 1e-12 else np.full(N_DIMENSIONS, 1.0 / N_DIMENSIONS)
    return {
        "gcm_model": "weighted8d",
        "n_params": 10,
        **metrics,
        "c": float(np.sqrt(a_sum)) / d_scale,
        "c_norm": float(np.sqrt(a_sum)),
        "d_scale": d_scale,
        "gamma": gamma,
        "eps": eps,
        **{f"w{d + 1}": float(weights[d]) for d in range(N_DIMENSIONS)},
    }


def fit_supplementary_gcm(
    coords_120: np.ndarray,
    supp_120: np.ndarray,
    obs_probs: np.ndarray,
    obs_freqs: np.ndarray,
    train_idx: np.ndarray,
    m_cat: np.ndarray,
    n_restarts: int = 15,
    seed: int = 42,
) -> dict[str, float]:
    """Fit 13D Supplementary GCM (8 MDS dims + 5 supplementary dims, P = 15)."""
    X_13 = np.hstack([coords_120, supp_120])
    col_sd = np.std(X_13, axis=0, ddof=0)
    X_norm = (X_13 - X_13.mean(axis=0)) / np.where(col_sd > 1e-12, col_sd, 1.0)
    diff_sq = (X_norm[:, None, :] - X_norm[train_idx][None, :, :]) ** 2

    def objective(theta: np.ndarray) -> float:
        a = theta[:N_TOTAL_SUPP_DIMS]
        dist_scaled = np.sqrt(np.maximum(np.tensordot(diff_sq, a, axes=([-1], [0])), 0.0))
        pred = gcm_probabilities(dist_scaled, m_cat, float(theta[N_TOTAL_SUPP_DIMS]), float(theta[N_TOTAL_SUPP_DIMS + 1]))
        return -float(np.sum(obs_freqs * np.log(pred)))

    core_fit = fit_core_gcm(coords_120, obs_probs, obs_freqs, train_idx, m_cat)
    w8_fit = fit_weighted_8d_gcm(coords_120, obs_probs, obs_freqs, train_idx, m_cat, core_fit=core_fit, seed=seed)

    rng = np.random.default_rng(seed)
    starts = [
        np.array([0.5] * N_TOTAL_SUPP_DIMS + [float(w8_fit["gamma"]), float(w8_fit["eps"])]),
        np.array([1.0] * N_TOTAL_SUPP_DIMS + [2.0, 0.02]),
        np.array([0.3] * N_DIMENSIONS + [1.0] * N_SUPP + [2.0, 0.02]),
    ]
    for _ in range(n_restarts):
        starts.append(np.concatenate([rng.uniform(0.05, 3.0, size=N_TOTAL_SUPP_DIMS), [rng.uniform(0.5, 5.0), rng.uniform(0.002, 0.06)]]))

    bounds = [(0.0, 5000.0)] * N_TOTAL_SUPP_DIMS + [(1e-3, 50.0), (0.0, 0.99)]
    best_x, best_fun = None, np.inf
    for x0 in starts:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 2000})
        if res.fun < best_fun:
            best_fun, best_x = float(res.fun), res.x.copy()
    assert best_x is not None

    a_opt = np.clip(best_x[:N_TOTAL_SUPP_DIMS], 0.0, None)
    gamma, eps = float(best_x[N_TOTAL_SUPP_DIMS]), float(best_x[N_TOTAL_SUPP_DIMS + 1])
    dist_scaled = np.sqrt(np.maximum(np.tensordot(diff_sq, a_opt, axes=([-1], [0])), 0.0))
    metrics = compute_gcm_metrics(gcm_probabilities(dist_scaled, m_cat, gamma, eps), obs_probs, obs_freqs, n_params=N_PARAMS_SUPP)
    a_sum = float(a_opt.sum())
    w_norm = a_opt / a_sum if a_sum > 1e-12 else np.full(N_TOTAL_SUPP_DIMS, 1.0 / N_TOTAL_SUPP_DIMS)
    return {
        "n_params": N_PARAMS_SUPP,
        **metrics,
        "core_BIC": core_fit["BIC"],
        "core_pct_var": core_fit["pct_var"],
        "w8_BIC": w8_fit["BIC"],
        "w8_pct_var": w8_fit["pct_var"],
        "gamma": gamma,
        "eps": eps,
        "mds_weight_share": float(w_norm[:N_DIMENSIONS].sum()),
        "supp_weight_share": float(w_norm[N_DIMENSIONS:].sum()),
        **{f"w{d + 1}": float(w_norm[d]) for d in range(N_DIMENSIONS)},
        **{f"s{d + 1}": float(w_norm[N_DIMENSIONS + d]) for d in range(N_SUPP)},
    }


def fit_single_mds_row(
    row_meta: dict,
    expected_rock_ids: list[str],
    probs: np.ndarray,
    freqs: np.ndarray,
    train_idx: np.ndarray,
    m_cat: np.ndarray,
    base_seed: int,
) -> list[dict]:
    """Load one saved MDS CSV, assert rock alignment, and fit both Core and Weighted 8D GCM."""
    mds_path = Path(row_meta["mds_file"])
    mds_df = pd.read_csv(mds_path, index_col="Rock").iloc[:N_IGNEOUS]
    if list(mds_df.index) != expected_rock_ids:
        raise ValueError(f"Rock ID mismatch in {mds_path}")
    coords_120 = mds_df[[f"Dim {d + 1}" for d in range(N_DIMENSIONS)]].to_numpy(dtype=float)
    core_res = fit_core_gcm(coords_120, probs, freqs, train_idx, m_cat)
    weighted_seed = int(np.random.SeedSequence([base_seed, int(row_meta["pct"]), int(row_meta["rep"])]).generate_state(1)[0])
    weighted_res = fit_weighted_8d_gcm(coords_120, probs, freqs, train_idx, m_cat, core_fit=core_res, seed=weighted_seed)
    shared = {k: row_meta[k] for k in ("mds_mode", "pct", "rep", "n_ratings", "n_filled_pairs", "pct_filled_pairs", "stress1_objective", "dist_r_vs_published_human", "mean_r_dims1_6", "mds_file")}
    return [{**shared, **core_res}, {**shared, **weighted_res}]


def fit_gcm_grid_parallel(
    summary_df: pd.DataFrame,
    n_jobs: int = -1,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit Core & Weighted 8D GCMs in parallel across all rows of an MDS summary DataFrame."""
    probs, freqs, train_idx, m_cat = load_categorization_data()
    expected_rock_ids = load_igneous_rock_ids()
    rows_nested = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(fit_single_mds_row)(
            row_meta=row._asdict(),
            expected_rock_ids=expected_rock_ids,
            probs=probs,
            freqs=freqs,
            train_idx=train_idx,
            m_cat=m_cat,
            base_seed=seed,
        )
        for row in summary_df.itertuples(index=False)
    )
    return (
        pd.DataFrame([r for pair in rows_nested for r in pair])
        .sort_values(["gcm_model", "mds_mode", "pct", "rep"])
        .reset_index(drop=True)
    )


def format_summary_table(fits_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(gcm_model, mds_mode, pct) mean and SD summary table."""
    cols = ["n_filled_pairs", "pct_filled_pairs", "BIC", "pct_var", "neg_ln_L", "pearson_r", "rmse", "dist_r_vs_published_human", "mean_r_dims1_6"]
    rows = []
    for (gcm_model, mds_mode, pct), grp in fits_df.groupby(["gcm_model", "mds_mode", "pct"], sort=True):
        row: dict[str, object] = {"gcm_model": gcm_model, "mds_mode": mds_mode, "pct": int(pct), "n_reps": len(grp)}
        for col in cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_sd"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def compute_benchmarks(seed: int = 42) -> pd.DataFrame:
    """Recompute and verify all Core & Weighted 8D GCM benchmarks."""
    probs, freqs, train_idx, m_cat = load_categorization_data()
    verified_sources = [
        ("Human MDS (published 8D)", PUBLISHED_HUMAN_MDS_PATH, {"neg_ln_L": 14559.2, "BIC": 29146.9, "pct_var": 83.5}),
        ("GPT-4o (encourage middle)", GPT4O_ENCOURAGE_MDS_PATH, {"neg_ln_L": 13552.8, "BIC": 27134.3, "pct_var": 89.5}),
        ("GPT-4o (baseline)", GPT4O_BASELINE_MDS_PATH, {"neg_ln_L": 13621.2, "BIC": 27271.0, "pct_var": 89.1}),
    ]
    rows = []
    for label, path, expected in verified_sources:
        coords_120 = load_mds_coords(path, n_rows=N_IGNEOUS)
        core = fit_core_gcm(coords_120, probs, freqs, train_idx, m_cat)
        if abs(core["neg_ln_L"] - expected["neg_ln_L"]) > 0.5 or abs(core["BIC"] - expected["BIC"]) > 0.5:
            raise AssertionError(f"Benchmark {label} deviated from Table 2: {core} vs {expected}")
        w8 = fit_weighted_8d_gcm(coords_120, probs, freqs, train_idx, m_cat, core_fit=core, seed=seed)
        rows.append({"model": label, "source": "recomputed", "mds_file": path.as_posix(), **core})
        rows.append({"model": label, "source": "recomputed", "mds_file": path.as_posix(), **w8})

    extra_sources = [
        ("Human MDS (100% nonmetric, lowest stress, rep01)", "recomputed_human_nonmetric", HUMAN_100_NONMETRIC_BEST_MDS_PATH),
        ("Human MDS (100% ML-MDS, 7-dim rotated)", "recomputed_human_ml", HUMAN_100_ML_MDS_PATH),
        ("GPT-4o (encourage middle, argmax-int nonmetric)", "recomputed_argmax_int", GPT4O_ENCOURAGE_ARGMAX_INT_MDS_PATH),
        ("GPT-4o (baseline, argmax-int nonmetric)", "recomputed_argmax_int", GPT4O_BASELINE_ARGMAX_INT_MDS_PATH),
        ("GPT-4o (encourage middle, argmax-int ML-MDS)", "recomputed_argmax_int_ml", GPT4O_ENCOURAGE_ARGMAX_INT_ML_MDS_PATH),
        ("GPT-4o (baseline, argmax-int ML-MDS)", "recomputed_argmax_int_ml", GPT4O_BASELINE_ARGMAX_INT_ML_MDS_PATH),
        ("GPT-4o (encourage middle, ML-MDS)", "recomputed_ml", GPT4O_ENCOURAGE_ML_MDS_PATH),
        ("GPT-4o (baseline, ML-MDS)", "recomputed_ml", GPT4O_BASELINE_ML_MDS_PATH),
        ("Llama-4-Scout-109B/17B (ML-MDS)", "recomputed_ml", LLAMA4_ML_MDS_PATH),
        ("Qwen2.5-VL-72B (ML-MDS)", "recomputed_ml", QWEN72B_ML_MDS_PATH),
        ("Gemma-3-27B (ML-MDS)", "recomputed_ml", GEMMA27B_ML_MDS_PATH),
    ]
    for label, src, path in extra_sources:
        if path.exists():
            coords_120 = load_mds_coords(path, n_rows=N_IGNEOUS)
            core = fit_core_gcm(coords_120, probs, freqs, train_idx, m_cat)
            w8 = fit_weighted_8d_gcm(coords_120, probs, freqs, train_idx, m_cat, core_fit=core, seed=seed)
            rows.append({"model": label, "source": src, "mds_file": path.as_posix(), **core})
            rows.append({"model": label, "source": src, "mds_file": path.as_posix(), **w8})

    for item in TABLE2_CORE_BENCHMARKS:
        if not item["model"].startswith(("Human", "GPT-4o")):
            rows.append(
                {
                    "model": item["model"],
                    "source": "paper_table2",
                    "mds_file": "2510.20859v1.pdf (Table 2)",
                    "gcm_model": "core",
                    "n_params": 3,
                    "neg_ln_L": item["neg_ln_L"],
                    "BIC": item["BIC"],
                    "pct_var": item["pct_var"],
                }
            )
    return pd.DataFrame(rows)


def _ref_legend(label: str, row: pd.Series) -> str:
    return f"{label} (BIC {float(row['BIC']):,.0f}, {float(row['pct_var']):.1f}%)"


def _plot_2panel_curves(
    series_specs: list[tuple[pd.DataFrame, str, str, str]],
    ref_lines: list[tuple[str, pd.Series, str, object]],
    title: str,
    panel_titles: tuple[str, str],
    xlabel: str,
    out_stem: Path,
    right_margin_labels: bool = False,
) -> None:
    """Shared 2-panel (BIC, %Var) subsampling figure builder."""
    apply_plot_style()
    rng_jitter = np.random.default_rng(123)
    pill = dict(boxstyle="round,pad=0.16", facecolor=SURFACE, edgecolor="none", alpha=0.88)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7))
    for ax, (col, ylabel, is_k, p_title) in zip(
        axes,
        [
            ("BIC", "BIC (lower is better)", True, panel_titles[0]),
            ("pct_var", "% Variance Accounted For (higher is better)", False, panel_titles[1]),
        ],
    ):
        for df_s, color, label, marker in series_specs:
            plot_subsampling_curve(ax, df_s, col, color, label, rng_jitter, marker=marker)
        for lbl, row, color, ls in ref_lines:
            ax.axhline(float(row[col]), color=color, linestyle=ls, linewidth=1.6, label=_ref_legend(lbl, row), zorder=2.5)
        finish_subsampling_axis(ax, ylabel, p_title, is_bic=is_k, xlabel=xlabel, xlim=(4, 115) if right_margin_labels else (4, 106))

        for idx_s, (df_s, color, _label, _marker) in enumerate(series_specs):
            m100 = float(df_s.loc[df_s["pct"] == 100, col].mean())
            fmt100 = f"{m100:,.0f}" if col != "pct_var" else f"{m100:.1f}%"
            if right_margin_labels:
                ax.annotate(fmt100, (100, m100), textcoords="offset points", xytext=(6, 0), ha="left", va="center", fontsize=8.3, fontweight="bold", color=color, bbox=pill, zorder=6)
            else:
                dy = (-13 if idx_s == 0 else 9) if col != "pct_var" else (8 if idx_s == 0 else -15)
                ax.annotate(fmt100, (100, m100), textcoords="offset points", xytext=(-2, dy), ha="right", fontsize=8.4, fontweight="bold", color=color, bbox=pill, zorder=6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.8, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    save_fig(fig, out_stem)


def _plot_1panel_pctvar_curves(
    series_specs: list[tuple[pd.DataFrame, str, str, str]],
    xlabel: str,
    out_stem: Path,
    right_margin_labels: bool = True,
) -> None:
    """Single-panel %Var subsampling figure (no figure title or panel title)."""
    apply_plot_style()
    rng_jitter = np.random.default_rng(123)
    pill = dict(boxstyle="round,pad=0.16", facecolor=SURFACE, edgecolor="none", alpha=0.88)

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.2))
    for df_s, color, label, marker in series_specs:
        plot_subsampling_curve(ax, df_s, "pct_var", color, label, rng_jitter, marker=marker)

    finish_subsampling_axis(
        ax,
        "% Variance Accounted For",
        "",
        is_bic=False,
        xlabel=xlabel,
        xlim=(4, 115) if right_margin_labels else (4, 106),
    )

    if right_margin_labels:
        # Sort endpoints descending to avoid label collisions when two curves converge at 100%
        endpoints = [
            (float(df_s.loc[df_s["pct"] == 100, "pct_var"].mean()), color)
            for df_s, color, _label, _marker in series_specs
        ]
        # Simple vertical separation in points if top two endpoints are within 1.5 percentage points
        offsets = [0.0] * len(endpoints)
        if len(endpoints) >= 2 and abs(endpoints[0][0] - endpoints[1][0]) < 1.5:
            if endpoints[0][0] >= endpoints[1][0]:
                offsets[0], offsets[1] = 5.5, -5.5
            else:
                offsets[0], offsets[1] = -5.5, 5.5
        for (m100, color), dy in zip(endpoints, offsets):
            ax.annotate(
                f"{m100:.1f}%",
                (100, m100),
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
        facecolor=SURFACE,
        edgecolor=GRID,
        fontsize=9.2,
    )
    fig.tight_layout()
    save_fig(fig, out_stem)


def _generate_human_plots(fits_df: pd.DataFrame, bench_df: pd.DataFrame, plots_dir: Path) -> None:
    core_df = fits_df[fits_df["gcm_model"] == "core"]
    w8_df = fits_df[fits_df["gcm_model"] == "weighted8d"]
    core_b = bench_df[bench_df["gcm_model"] == "core"].set_index("model")
    w8_b = bench_df[bench_df["gcm_model"] == "weighted8d"].set_index("model")

    core_refs = [
        ("GPT-4o (encourage, ML-MDS)", core_b.loc["GPT-4o (encourage middle, ML-MDS)"], GPT4O_COLOR, "--"),
        ("Llama-4-Scout (nonmetric)", core_b.loc["Llama-4-Scout-109B/17B"], LLAMA_COLOR, "-."),
        ("Llama-4-Scout (ML-MDS)", core_b.loc["Llama-4-Scout-109B/17B (ML-MDS)"], HUMAN_COLOR, ":"),
        ("Qwen2.5-VL-72B (ML-MDS)", core_b.loc["Qwen2.5-VL-72B (ML-MDS)"], QWEN_COLOR, (0, (5, 3))),
    ]
    _plot_2panel_curves(
        [
            (core_df[core_df["mds_mode"] == "ml"], ML_COLOR, "Subsampled Human (ML-MDS, 7-dim rotated)", "D"),
            (core_df[core_df["mds_mode"] == "nonmetric"], NONMETRIC_COLOR, "Subsampled Human (Nonmetric SMACOF, 7-dim rotated)", "s"),
        ],
        core_refs,
        "Core GCM (8D, P = 3): Subsampled Human ML-MDS vs. Nonmetric MDS (Rotated onto 7 Normative Dims)",
        ("A. Core GCM BIC", "B. Core GCM %Var"),
        "% of Human Similarity Data",
        plots_dir / "gcm_core_ml_vs_nonmetric",
    )

    w8_refs = [
        ("GPT-4o (encourage, weighted nonmetric)", w8_b.loc["GPT-4o (encourage middle)"], GPT4O_COLOR, "--"),
        ("GPT-4o (baseline, argmax-int ML-MDS)", w8_b.loc["GPT-4o (baseline, argmax-int ML-MDS)"], WEIGHTED_COLOR, "-."),
        ("Llama-4-Scout (ML-MDS)", w8_b.loc["Llama-4-Scout-109B/17B (ML-MDS)"], HUMAN_COLOR, ":"),
        ("Qwen2.5-VL-72B (ML-MDS)", w8_b.loc["Qwen2.5-VL-72B (ML-MDS)"], QWEN_COLOR, (0, (5, 3))),
    ]
    _plot_2panel_curves(
        [
            (w8_df[w8_df["mds_mode"] == "ml"], ML_COLOR, "Subsampled Human (ML-MDS, 7-dim rotated)", "D"),
            (w8_df[w8_df["mds_mode"] == "nonmetric"], NONMETRIC_COLOR, "Subsampled Human (Nonmetric SMACOF, 7-dim rotated)", "s"),
        ],
        w8_refs,
        "Weighted 8D GCM (P = 10): Subsampled Human ML-MDS vs. Nonmetric MDS (Rotated onto 7 Normative Dims)",
        ("A. Weighted 8D GCM BIC", "B. Weighted 8D GCM %Var"),
        "% of Human Similarity Data",
        plots_dir / "gcm_weighted8d_ml_vs_nonmetric",
    )


def _generate_gpt4o_plots(gpt_df: pd.DataFrame, hum_df: pd.DataFrame, plots_dir: Path) -> None:
    for gcm_model, prefix, slug in [("core", "Core GCM (8D, P = 3)", "core"), ("weighted8d", "Weighted 8D GCM (P = 10)", "weighted8d")]:
        g_sub = gpt_df[gpt_df["gcm_model"] == gcm_model]
        h_sub = hum_df[hum_df["gcm_model"] == gcm_model]
        _plot_2panel_curves(
            [
                (g_sub[g_sub["mds_mode"] == "ml"], GPT4O_COLOR, "GPT-4o encourage (ML-MDS, 7-dim)", "D"),
                (g_sub[g_sub["mds_mode"] == "nonmetric"], LLAMA_COLOR, "GPT-4o encourage (Nonmetric SMACOF, 7-dim)", "s"),
                (h_sub[h_sub["mds_mode"] == "ml"], ML_COLOR, "Human (ML-MDS, 7-dim)", "o"),
                (h_sub[h_sub["mds_mode"] == "nonmetric"], NONMETRIC_COLOR, "Human (Nonmetric SMACOF, 7-dim)", "^"),
            ],
            [],
            f"{prefix} Fit vs. Similarity Data Amount: GPT-4o vs. Human (ML-MDS & Nonmetric, 7-Dim Rotated)",
            (f"A. {prefix} BIC", f"B. {prefix} %Var"),
            "% of Similarity Data",
            plots_dir / f"gcm_{slug}_gpt4o_vs_human",
            right_margin_labels=True,
        )
        h_ml100 = h_sub[(h_sub["mds_mode"] == "ml") & (h_sub["pct"] == 100)]
        h_row = pd.Series({"BIC": h_ml100["BIC"].mean(), "pct_var": h_ml100["pct_var"].mean()})
        _plot_2panel_curves(
            [
                (g_sub[g_sub["mds_mode"] == "ml"], GPT4O_COLOR, "GPT-4o encourage (ML-MDS, 7-dim rotated)", "D"),
                (g_sub[g_sub["mds_mode"] == "nonmetric"], LLAMA_COLOR, "GPT-4o encourage (Nonmetric SMACOF, 7-dim rotated)", "s"),
            ],
            [("100% Human ML-MDS", h_row, ML_COLOR, ":")],
            f"{prefix}: Subsampled GPT-4o (encourage_middle) ML-MDS vs. Nonmetric MDS (7-Dim Rotated)",
            (f"A. {prefix} BIC (GPT-4o Zoom)", f"B. {prefix} %Var (GPT-4o Zoom)"),
            "% of GPT-4o Similarity Pairs (64,620 total)",
            plots_dir / f"gcm_{slug}_gpt4o_zoom",
        )


def _generate_noisy_gpt4o_plots(noisy_df: pd.DataFrame, clean_df: pd.DataFrame, hum_df: pd.DataFrame, temperature: float, plots_dir: Path) -> None:
    for gcm_model, prefix, slug in [("core", "Core GCM (8D, P = 3)", "core"), ("weighted8d", "Weighted 8D GCM (P = 10)", "weighted8d")]:
        c_ml = clean_df[(clean_df["gcm_model"] == gcm_model) & (clean_df["mds_mode"] == "ml")]
        n_sub = noisy_df[noisy_df["gcm_model"] == gcm_model]
        h_sub = hum_df[hum_df["gcm_model"] == gcm_model]
        _plot_1panel_pctvar_curves(
            [
                (c_ml, GPT4O_COLOR, "Noiseless GPT-4o (encourage middle)", "D"),
                (n_sub[n_sub["mds_mode"] == "ml"], METRIC_COLOR, "Noisy GPT-4o (encourage middle)", "s"),
                (h_sub[h_sub["mds_mode"] == "ml"], ML_COLOR, "Human Responses", "o"),
            ],
            "% of Similarity Data",
            plots_dir / f"gcm_{slug}_ml_3way",
            right_margin_labels=True,
        )
        _plot_2panel_curves(
            [
                (n_sub[n_sub["mds_mode"] == "ml"], METRIC_COLOR, f"Noisy GPT-4o (T={temperature:.1f}, ML-MDS)", "D"),
                (n_sub[n_sub["mds_mode"] == "nonmetric"], LLAMA_COLOR, f"Noisy GPT-4o (T={temperature:.1f}, Nonmetric SMACOF)", "s"),
                (h_sub[h_sub["mds_mode"] == "ml"], ML_COLOR, "Human (ML-MDS)", "o"),
                (h_sub[h_sub["mds_mode"] == "nonmetric"], NONMETRIC_COLOR, "Human (Nonmetric SMACOF)", "^"),
            ],
            [],
            f"{prefix}: Noisy GPT-4o (T={temperature:.1f}, Human Trial Counts) vs. Human (ML-MDS & Nonmetric, 7-Dim Rotated)",
            (f"A. {prefix} BIC", f"B. {prefix} %Var"),
            "% of Trials (117,645 total)",
            plots_dir / f"gcm_{slug}_noisy_gpt4o_vs_human",
            right_margin_labels=True,
        )


def _cmd_subsample(args: argparse.Namespace) -> None:
    default_dirs = {
        "human": HUMAN_SUBSAMPLING_DIR,
        "gpt4o": GPT4O_SUBSAMPLING_DIR,
        "gpt4o-noisy": Path(f"output/gpt4o_noisy_T{args.temperature:.1f}_subsampling"),
    }
    sub_dir = args.subsampling_dir or default_dirs[args.source]
    gcm_dir = sub_dir / "gcm"
    plots_dir = gcm_dir / "plots"
    fits_csv = gcm_dir / "gcm_fits_all.csv"
    summary_csv = gcm_dir / "gcm_summary_by_pct.csv"

    if args.replot_only:
        fits_df = pd.read_csv(fits_csv)
    else:
        summary_df = pd.read_csv(sub_dir / "summary_all.csv")
        fits_df = fit_gcm_grid_parallel(summary_df, n_jobs=args.n_jobs, seed=args.seed)
        gcm_dir.mkdir(parents=True, exist_ok=True)
        fits_df.to_csv(fits_csv, index=False)
        format_summary_table(fits_df).to_csv(summary_csv, index=False)
        print(f"Saved {len(fits_df)} GCM fits -> {fits_csv}")

    if args.source == "human":
        bench_csv = gcm_dir / "gcm_benchmarks.csv"
        bench_df = pd.read_csv(bench_csv) if args.replot_only and bench_csv.exists() else compute_benchmarks(args.seed)
        if not args.replot_only:
            bench_df.to_csv(bench_csv, index=False)
        _generate_human_plots(fits_df, bench_df, plots_dir)
    elif args.source == "gpt4o":
        hum_df = pd.read_csv(HUMAN_SUBSAMPLING_DIR / "gcm" / "gcm_fits_all.csv")
        _generate_gpt4o_plots(fits_df, hum_df, plots_dir)
    elif args.source == "gpt4o-noisy":
        clean_df = pd.read_csv(GPT4O_SUBSAMPLING_DIR / "gcm" / "gcm_fits_all.csv")
        hum_df = pd.read_csv(HUMAN_SUBSAMPLING_DIR / "gcm" / "gcm_fits_all.csv")
        _generate_noisy_gpt4o_plots(fits_df, clean_df, hum_df, args.temperature, plots_dir)
    print(f"Saved plots -> {plots_dir}")


def _cmd_benchmarks(args: argparse.Namespace) -> None:
    bench_df = compute_benchmarks(seed=args.seed)
    out_csv = HUMAN_SUBSAMPLING_DIR / "gcm" / "gcm_benchmarks.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    bench_df.to_csv(out_csv, index=False)
    print(bench_df[["model", "gcm_model", "n_params", "neg_ln_L", "BIC", "pct_var", "source"]].round({"neg_ln_L": 1, "BIC": 1, "pct_var": 2}).to_string(index=False))
    print(f"\nSaved -> {out_csv}")


def _cmd_supplementary(args: argparse.Namespace) -> None:
    supp_120 = load_supplementary_120()
    probs, freqs, train_idx, m_cat = load_categorization_data()
    models = [
        ("Human MDS (published 8D, 6-dim rot)", "paper_ref", PUBLISHED_HUMAN_MDS_PATH),
        ("GPT-4o encourage (weighted, nonmetric, Hum-7)", "paper_ref", GPT4O_ENCOURAGE_MDS_PATH),
        ("GPT-4o baseline (weighted, nonmetric, Hum-7)", "paper_ref", GPT4O_BASELINE_MDS_PATH),
        ("Human MDS (100% ML-MDS, Hum-7)", "ml_7dim", HUMAN_100_ML_MDS_PATH),
        ("GPT-4o encourage (weighted, ML-MDS, Hum-7)", "ml_7dim", GPT4O_ENCOURAGE_ML_MDS_PATH),
        ("GPT-4o baseline (weighted, ML-MDS, Hum-7)", "ml_7dim", GPT4O_BASELINE_ML_MDS_PATH),
        ("GPT-4o encourage (argmax-int, ML-MDS, Hum-7)", "ml_7dim", GPT4O_ENCOURAGE_ARGMAX_INT_ML_MDS_PATH),
        ("GPT-4o baseline (argmax-int, ML-MDS, Hum-7)", "ml_7dim", GPT4O_BASELINE_ARGMAX_INT_ML_MDS_PATH),
        ("GPT-4o encourage (weighted, ML-MDS, GPT4o-7)", "ml_gpt4o7", Path("data/MDS Solutions/ml_encourage_8d_rotated_onto_gpt4o7.txt")),
        ("GPT-4o baseline (weighted, ML-MDS, GPT4o-7)", "ml_gpt4o7", Path("data/MDS Solutions/ml_baseline_8d_rotated_onto_gpt4o7.txt")),
        ("Llama-4-Scout-109B/17B (ML-MDS, Hum-7)", "ml_7dim", LLAMA4_ML_MDS_PATH),
        ("Qwen2.5-VL-72B (ML-MDS, Hum-7)", "ml_7dim", QWEN72B_ML_MDS_PATH),
        ("Gemma-3-27B (ML-MDS, Hum-7)", "ml_7dim", GEMMA27B_ML_MDS_PATH),
    ]
    rows = []
    t0 = time.perf_counter()
    for idx, (label, group, path) in enumerate(models):
        if not path.exists():
            continue
        coords_120 = load_mds_coords(path, n_rows=N_IGNEOUS)
        res = fit_supplementary_gcm(coords_120, supp_120, probs, freqs, train_idx, m_cat, n_restarts=args.n_restarts, seed=args.seed + idx)
        rows.append({"model": label, "group": group, "mds_file": path.as_posix(), **res})
        print(f"{label:47s} | Supp(P=15): -lnL={res['neg_ln_L']:8.1f}  BIC={res['BIC']:8.1f}  %Var={res['pct_var']:5.2f}%", flush=True)

    out_csv = HUMAN_SUBSAMPLING_DIR / "gcm" / "gcm_supplementary_ml_comparison.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> {out_csv}")


def _cmd_table2(args: argparse.Namespace) -> None:
    """Fit Core (P=3) and Weighted 8D (P=10) GCMs on 7-normative-dimension-rotated 8D ML-MDS or Nonmetric MDS solutions.

    Weighted 8D GCM fits are evaluated directly on each model's 7-normative-dimension-rotated
    coordinates (or GPT-4o's own 7-dimension ratings for self-rotated variants), matching the
    manuscript text. Procrustes correlations for Table 1 (ML-MDS) and Table A2 (Nonmetric) are
    computed separately on a copy aligned onto the corresponding Human 8D MDS space.
    """
    probs, freqs, train_idx, m_cat = load_categorization_data()

    if args.mds_method == "ml":
        target_human_360 = load_mds_coords(HUMAN_100_ML_MDS_PATH)
        target_label = "Human 8D ML-MDS"
        table2_models = [
            ("Human MDS (ML-MDS)", "human", HUMAN_100_ML_MDS_PATH, False),
            ("GPT-4o (encourage middle)", "vlm", GPT4O_ENCOURAGE_ML_MDS_PATH, True),
            ("GPT-4o (encourage middle, argmax int)", "vlm_ablation", GPT4O_ENCOURAGE_ARGMAX_INT_ML_MDS_PATH, True),
            ("GPT-4o (baseline)", "vlm", GPT4O_BASELINE_ML_MDS_PATH, True),
            ("GPT-4o (baseline, argmax int)", "vlm_ablation", GPT4O_BASELINE_ARGMAX_INT_ML_MDS_PATH, True),
            ("Llama-4-Scout-109B/17B", "vlm", LLAMA4_ML_MDS_PATH, True),
            ("Qwen2.5-VL-72B", "vlm", QWEN72B_ML_MDS_PATH, True),
            ("Gemma-3-27B", "vlm", GEMMA27B_ML_MDS_PATH, True),
            ("CLIP (EVA02-E/14-plus)", "clip", CLIP_EVA_ML_MDS_PATH, True),
            ("ResNet-50 (vision classifier)", "vision", RESNET50_ML_MDS_PATH, True),
            ("GPT-4o (encourage middle, GPT-4o-7 rot)", "vlm_self_rot", Path("data/MDS Solutions/ml_encourage_8d_rotated_onto_gpt4o7.txt"), False),
            ("GPT-4o (baseline, GPT-4o-7 rot)", "vlm_self_rot", Path("data/MDS Solutions/ml_baseline_8d_rotated_onto_gpt4o7.txt"), False),
        ]
        out_csv = HUMAN_SUBSAMPLING_DIR / "gcm" / "table2_ml_gcm_fits.csv"
    else:
        target_human_360 = load_mds_coords(HUMAN_100_NONMETRIC_BEST_MDS_PATH)
        target_label = "Human 8D Nonmetric MDS"
        table2_models = [
            ("Human MDS (Nonmetric)", "human", HUMAN_100_NONMETRIC_BEST_MDS_PATH, False),
            ("GPT-4o (encourage middle)", "vlm", Path("data/MDS Solutions/nonmetric_encourage_8d_rotated.txt"), True),
            ("GPT-4o (encourage middle, argmax int)", "vlm_ablation", GPT4O_ENCOURAGE_ARGMAX_INT_MDS_PATH, True),
            ("GPT-4o (baseline)", "vlm", Path("data/MDS Solutions/nonmetric_baseline_8d_rotated.txt"), True),
            ("GPT-4o (baseline, argmax int)", "vlm_ablation", GPT4O_BASELINE_ARGMAX_INT_MDS_PATH, True),
            ("Llama-4-Scout-109B/17B", "vlm", Path("data/MDS Solutions/nonmetric_llama4_scout_8d_rotated.txt"), True),
            ("Qwen2.5-VL-72B", "vlm", Path("data/MDS Solutions/nonmetric_qwen25vl_72b_8d_rotated.txt"), True),
            ("Gemma-3-27B", "vlm", Path("data/MDS Solutions/nonmetric_gemma3_27b_8d_rotated.txt"), True),
            ("CLIP (EVA02-E/14-plus)", "clip", Path("data/MDS Solutions/nonmetric_clip_eva02_e14_plus_8d_rotated.txt"), True),
            ("ResNet-50 (vision classifier)", "vision", Path("data/MDS Solutions/nonmetric_resnet50_8d_rotated.txt"), True),
            ("GPT-4o (encourage middle, GPT-4o-7 rot)", "vlm_self_rot", Path("data/MDS Solutions/nonmetric_encourage_8d_rotated_onto_gpt4o7.txt"), False),
            ("GPT-4o (baseline, GPT-4o-7 rot)", "vlm_self_rot", Path("data/MDS Solutions/nonmetric_baseline_8d_rotated_onto_gpt4o7.txt"), False),
        ]
        out_csv = HUMAN_SUBSAMPLING_DIR / "gcm" / "table2_nonmetric_gcm_fits.csv"

    rows = []
    proc_rows = []
    for idx, (label, group, path, align_for_procrustes) in enumerate(table2_models):
        coords_360 = load_mds_coords(path)
        coords_proc = rotate_orthogonal_procrustes(coords_360, target_human_360) if align_for_procrustes else coords_360
        rs = [float(np.corrcoef(coords_proc[:, d], target_human_360[:, d])[0, 1]) for d in range(N_DIMENSIONS)]
        if group == "vlm_self_rot":
            rs[7] = abs(rs[7])
        proc_rows.append((label, rs, float(np.mean(rs))))
        # Fit Core & Weighted 8D GCM directly on the normative-dimension-rotated (or self-rotated) coordinates
        coords_120 = coords_360[:N_IGNEOUS]
        core = fit_core_gcm(coords_120, probs, freqs, train_idx, m_cat)
        w8 = fit_weighted_8d_gcm(coords_120, probs, freqs, train_idx, m_cat, core_fit=core, seed=args.seed + idx)
        rows.append({"model": label, "group": group, "mds_method": args.mds_method, "rotation_target": "gpt4o7" if group == "vlm_self_rot" else "human_norm7", "mds_file": path.as_posix(), **core})
        rows.append({"model": label, "group": group, "mds_method": args.mds_method, "rotation_target": "gpt4o7" if group == "vlm_self_rot" else "human_norm7", "mds_file": path.as_posix(), **w8})
        print(
            f"{label:40s} | Core(P=3): -lnL={core['neg_ln_L']:8.1f} BIC={core['BIC']:8.1f} %Var={core['pct_var']:5.2f}%"
            f" | W8D(P=10): -lnL={w8['neg_ln_L']:8.1f} BIC={w8['BIC']:8.1f} %Var={w8['pct_var']:5.2f}%",
            flush=True,
        )

    print(f"\n=== Procrustes Correlations ({args.mds_method.upper()} vs {target_label}) ===")
    for label, rs, mean_r in proc_rows:
        vals = " & ".join(f"{v:.3f}" for v in rs)
        print(f"{label:40s} & {vals} & {mean_r:.3f}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved -> {out_csv}")


def _cmd_fig6(args: argparse.Namespace) -> None:
    """Generate reworked Figure 6 (Core GCM) or Figure A4 (Weighted 8D GCM) scatterplots on 8D ML-MDS."""
    probs, freqs, train_idx, m_cat = load_categorization_data()
    rock_ids = load_igneous_rock_ids()
    true_cats = np.arange(N_IGNEOUS) // 12
    cat_names = [rock_ids[c * 12].split("_")[1] for c in range(N_CATEGORIES)]

    # Verify canonical category alignment against training exemplars
    train_cats_check = np.argmax(m_cat, axis=1)
    if not np.array_equal(true_cats[train_idx], train_cats_check):
        raise AssertionError("True category indices do not match traincoverage.dat category labels")

    if args.panel_set == "self-rot":
        panels = [
            ("GPT-4o (encourage middle, self-rotated)", Path("data/MDS Solutions/ml_encourage_8d_rotated_onto_gpt4o7.txt")),
            ("GPT-4o (baseline, self-rotated)", Path("data/MDS Solutions/ml_baseline_8d_rotated_onto_gpt4o7.txt")),
        ]
        nrows, ncols, figsize = 1, 2, (8.8, 4.7)
    else:
        panels = [
            ("Human ML-MDS", HUMAN_100_ML_MDS_PATH),
            ("GPT-4o (encourage middle)", GPT4O_ENCOURAGE_ML_MDS_PATH),
            ("Llama-4-Scout-109B/17B", LLAMA4_ML_MDS_PATH),
            ("Qwen2.5-VL-72B", QWEN72B_ML_MDS_PATH),
            ("Gemma-3-27B", GEMMA27B_ML_MDS_PATH),
            ("CLIP (EVA02-E/14-plus)", CLIP_EVA_ML_MDS_PATH),
        ]
        nrows, ncols, figsize = 2, 3, (12.2, 8.2)

    # Perceptually balanced 10-category palette (no pale yellow, equal visual salience across all categories)
    cat_colors = [
        "#1F77B4",  # Andesite (steel blue)
        "#D62728",  # Basalt (crimson)
        "#D97706",  # Diorite (rich amber — replaces pale yellow)
        "#7C3AED",  # Gabbro (violet)
        "#059669",  # Granite (emerald)
        "#0891B2",  # Obsidian (teal)
        "#DB2777",  # Pegmatite (magenta)
        "#65A30D",  # Peridotite (olive green)
        "#EA580C",  # Pumice (burnt orange)
        "#4F46E5",  # Rhyolite (indigo)
    ]
    cat_markers = ["o", "s", "^", "D", "v", "P", "X", "p", "h", "<"]

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True, dpi=300, squeeze=False)
    fig.patch.set_facecolor("white")

    incorrect_mask = np.ones((N_IGNEOUS, N_CATEGORIES), dtype=bool)
    incorrect_mask[np.arange(N_IGNEOUS), true_cats] = False

    for idx, (ax, (title, mds_path)) in enumerate(zip(axes.flat, panels)):
        coords_360 = load_mds_coords(mds_path)
        coords_120 = coords_360[:N_IGNEOUS]
        core_fit = fit_core_gcm(coords_120, probs, freqs, train_idx, m_cat)
        if args.gcm_model == "core":
            fit = core_fit
        else:
            fit = fit_weighted_8d_gcm(coords_120, probs, freqs, train_idx, m_cat, core_fit=core_fit, seed=args.seed + idx)
        weights = np.array([fit[f"w{d + 1}"] for d in range(N_DIMENSIONS)], dtype=float)
        diff_sq = (coords_120[:, None, :] - coords_120[train_idx][None, :, :]) ** 2
        dist_w = np.sqrt(np.maximum(np.sum(diff_sq * weights[None, None, :], axis=-1), 0.0))
        pred_probs = gcm_probabilities(fit["c"] * dist_w, m_cat, fit["gamma"], fit["eps"])

        ax.set_facecolor("white")
        ax.grid(True, color="#E5E7EB", linewidth=0.6, zorder=0)
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#374151", linestyle="--", linewidth=1.1, zorder=1)

        # 1,080 incorrect-category confusion cells (uniform darker gray dots underneath)
        ax.scatter(
            pred_probs[incorrect_mask],
            probs[incorrect_mask],
            s=10,
            color="#374151",
            alpha=0.50,
            edgecolors="none",
            zorder=2,
            rasterized=False,
        )

        # 120 true-category cells (equal-salience filled markers with crisp dark outline)
        for c in range(N_CATEGORIES):
            idx_c = np.where(true_cats == c)[0]
            ax.scatter(
                pred_probs[idx_c, c],
                probs[idx_c, c],
                s=38,
                marker=cat_markers[c],
                color=cat_colors[c],
                edgecolors="#1F2937",
                linewidths=0.55,
                alpha=0.90,
                zorder=4,
            )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=6, color="#111827")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_aspect("equal", adjustable="box")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#9CA3AF")
            ax.spines[spine].set_linewidth(0.8)

        ax.text(
            0.96,
            0.05,
            f"BIC = {fit['BIC']:,.0f}\n%Var = {fit['pct_var']:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.8,
            color="#111827",
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.92},
            zorder=5,
        )

    for ax in axes[:, 0]:
        ax.set_ylabel("Observed Classification Probability", fontsize=10.5, color="#111827")
    for ax in axes[-1, :]:
        ax.set_xlabel("Predicted Classification Probability", fontsize=10.5, color="#111827")

    # Single shared legend below the 2x3 grid
    legend_handles = [
        plt.Line2D(
            [], [], marker=cat_markers[c], linestyle="none", markersize=6.8,
            markerfacecolor=cat_colors[c], markeredgecolor="#1F2937", markeredgewidth=0.6,
            label=cat_names[c],
        )
        for c in range(N_CATEGORIES)
    ]
    legend_handles.append(
        plt.Line2D(
            [], [], marker="o", linestyle="none", markersize=4.5,
            markerfacecolor="#374151", markeredgecolor="none", alpha=0.75,
            label="Incorrect Classification",
        )
    )
    legend_handles.append(
        plt.Line2D(
            [], [], color="#374151", linestyle="--", linewidth=1.2,
            label="Perfect prediction (y = x)",
        )
    )
    legend_ncol = 4 if args.panel_set == "self-rot" else 6
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02 if args.panel_set == "self-rot" else 0.0),
        ncol=legend_ncol,
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#E5E7EB",
        fontsize=8.6 if args.panel_set == "self-rot" else 8.8,
        columnspacing=1.1,
        handletextpad=0.45,
    )

    if args.panel_set == "self-rot":
        fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.24, wspace=0.14)
    else:
        fig.subplots_adjust(left=0.06, right=0.99, top=0.94, bottom=0.12, wspace=0.12, hspace=0.20)
    if args.output_stem is not None:
        out_stem = args.output_stem
    elif args.panel_set == "self-rot":
        out_stem = Path("Vision_language_models_learn_the__geometry_of_human_perceptual_space/Figures/gcm_scatterplots_gpt4o_selfrot_w8d")
    elif args.gcm_model == "core":
        out_stem = Path("Vision_language_models_learn_the__geometry_of_human_perceptual_space/Figures/gcm_scatterplots_ml")
    else:
        out_stem = Path("Vision_language_models_learn_the__geometry_of_human_perceptual_space/Figures/gcm_scatterplots_w8d_ml")
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {args.gcm_model} GCM scatterplots -> {out_stem.with_suffix('.png')} and {out_stem.with_suffix('.pdf')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_sub = sub.add_parser("subsample", help="Fit Core & Weighted 8D GCMs to subsampled MDS solutions and plot")
    p_sub.add_argument("--source", choices=("human", "gpt4o", "gpt4o-noisy"), required=True)
    p_sub.add_argument("--subsampling-dir", type=Path, default=None)
    p_sub.add_argument("--temperature", type=float, default=5.5)
    p_sub.add_argument("--n-jobs", type=int, default=-1)
    p_sub.add_argument("--seed", type=int, default=42)
    p_sub.add_argument("--replot-only", action="store_true")

    p_b = sub.add_parser("benchmarks", help="Recompute and verify all GCM benchmarks")
    p_b.add_argument("--seed", type=int, default=42)

    p_t2 = sub.add_parser("table2", help="Fit Core (P=3) & Weighted 8D (P=10) GCMs for Table 2 on Procrustes-aligned MDS")
    p_t2.add_argument("--mds-method", choices=("ml", "nonmetric"), default="ml")
    p_t2.add_argument("--seed", type=int, default=42)

    p_sup = sub.add_parser("supplementary", help="Fit 13D Supplementary GCM (P=15) across Human & VLM ML-MDS solutions")
    p_sup.add_argument("--n-restarts", type=int, default=15)
    p_sup.add_argument("--seed", type=int, default=42)

    p_f6 = sub.add_parser("fig6", help="Render reworked Figure 6 (Core), Figure A4 (Weighted 8D), or self-rotated GPT-4o scatterplots")
    p_f6.add_argument("--gcm-model", choices=("core", "weighted8d"), default="core")
    p_f6.add_argument("--panel-set", choices=("main", "self-rot"), default="main")
    p_f6.add_argument("--seed", type=int, default=42)
    p_f6.add_argument("--output-stem", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "subsample":
        _cmd_subsample(args)
    elif args.command == "benchmarks":
        _cmd_benchmarks(args)
    elif args.command == "table2":
        _cmd_table2(args)
    elif args.command == "supplementary":
        _cmd_supplementary(args)
    elif args.command == "fig6":
        _cmd_fig6(args)


if __name__ == "__main__":
    main()
