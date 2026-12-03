"""Unified 8D MDS fitting, subsampling, and Procrustes rotation for the 360-rock studies.

Supports both full-data VLM MDS fitting (weighted-average and argmax-integer) and
10%-100% subsampling across Human, GPT-4o, and temperature-noised GPT-4o datasets
using Metric SMACOF, metric-initialized Nonmetric SMACOF, and Nosofsky (2018) ML-MDS.

Usage:
    python fit_mds.py vlm [--rating-type weighted|argmax-int] [--method ml|nonmetric|both]
    python fit_mds.py subsample --source human|gpt4o|gpt4o-noisy [--mds-mode ml|nonmetric|both]
"""

from __future__ import annotations

from rocklib import pin_blas_threads

pin_blas_threads()

import argparse
import json
import time
from pathlib import Path

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import isotonic_regression, minimize
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist
from sklearn.metrics import euclidean_distances

from rocklib.loaders import (
    N_ROCKS,
    PUBLISHED_HUMAN_MDS_PATH,
    ROCKS_TABLE_PATH,
    SIMILARITY_DATA_DIR,
    load_human_trials,
    load_rock_table,
    load_similarity_matrix,
)
from rocklib.logprobs import extract_argmax_int_from_raw, load_logprob_matrix_from_raw

N_DIMENSIONS = 8

TARGET_DIM_COLUMNS = [
    "Lightness",
    "Grain Size",
    "Roughness",
    "Shininess",
    "Organization",
    "Munsell Chroma",
    "x'",
]

DIM_SUMMARY_COLS = [
    "r_lightness",
    "r_grain_size",
    "r_roughness",
    "r_shininess",
    "r_organization",
    "r_munsell_chroma",
    "r_x_prime",
]

SUMMARY_COLUMNS = [
    "mds_mode",
    "pct",
    "rep",
    "sample_seed",
    "n_ratings",
    "n_filled_pairs",
    "pct_filled_pairs",
    "min_row_degree",
    "is_connected",
    "resample_attempts",
    "n_init",
    "best_init",
    "n_iter",
    "stress1_objective",
    "stress1_metric",
    "stress1_nonmetric_primary",
    "dist_r_vs_published_human",
    *DIM_SUMMARY_COLS,
    "mean_r_dims1_6",
    "mean_r_dims1_7",
    "elapsed_sec",
    "mds_file",
]

MODE_IDS = {"metric": 1, "nonmetric": 2, "ml": 3}

VLM_WEIGHTED_MODELS = [
    (
        "GPT-4o baseline",
        "matrix",
        Path("output/baseline_360/chatgpt_360_similarity_matrix.csv"),
        Path("data/MDS Solutions/ml_baseline_8d_rotated.txt"),
        Path("data/MDS Solutions/rotated_baseline_8d_onto_norm7.txt"),
    ),
    (
        "GPT-4o encourage_middle",
        "matrix",
        Path("output/encourage_middle_360/chatgpt_encourage_middle_360_similarity_matrix.csv"),
        Path("data/MDS Solutions/ml_encourage_8d_rotated.txt"),
        Path("data/MDS Solutions/rotated_encourage_8d_onto_norm7.txt"),
    ),
    (
        "Llama-4-Scout-109B/17B",
        "pairs",
        Path("output/vlm_360/llama4_scout_360/similarities.csv"),
        Path("data/MDS Solutions/ml_llama4_scout_8d_rotated.txt"),
        None,
    ),
    (
        "Qwen2.5-VL-72B",
        "pairs",
        Path("output/vlm_360/qwen2_5vl_72b_360/similarities.csv"),
        Path("data/MDS Solutions/ml_qwen25vl_72b_8d_rotated.txt"),
        None,
    ),
    (
        "Gemma-3-27B",
        "pairs",
        Path("output/vlm_360/gemma3_27b_360/similarities.csv"),
        Path("data/MDS Solutions/ml_gemma3_27b_8d_rotated.txt"),
        None,
    ),
]

ARGMAX_INT_RUNS = [
    {
        "slug": "baseline",
        "label": "GPT-4o (baseline)",
        "raw_jsonl_gz": Path("output/baseline_360/raw_responses.jsonl.gz"),
        "sim_csv": Path("output/baseline_360/similarities.csv"),
        "out_pairs_csv": Path("output/baseline_360/similarities_argmax_int.csv"),
        "out_matrix_csv": Path("output/baseline_360/chatgpt_360_argmax_int_similarity_matrix.csv"),
        "out_nonmetric_txt": Path("data/MDS Solutions/nonmetric_argmax_int_baseline_8d_rotated.txt"),
        "out_ml_txt": Path("data/MDS Solutions/ml_argmax_int_baseline_8d_rotated.txt"),
        "weighted_nonmetric_txt": Path("data/MDS Solutions/rotated_baseline_8d_onto_norm7.txt"),
        "weighted_ml_txt": Path("data/MDS Solutions/ml_baseline_8d_rotated.txt"),
    },
    {
        "slug": "encourage",
        "label": "GPT-4o (encourage middle)",
        "raw_jsonl_gz": Path("output/encourage_middle_360/raw_responses.jsonl.gz"),
        "sim_csv": Path("output/encourage_middle_360/similarities.csv"),
        "out_pairs_csv": Path("output/encourage_middle_360/similarities_argmax_int.csv"),
        "out_matrix_csv": Path("output/encourage_middle_360/chatgpt_encourage_middle_360_argmax_int_similarity_matrix.csv"),
        "out_nonmetric_txt": Path("data/MDS Solutions/nonmetric_argmax_int_encourage_8d_rotated.txt"),
        "out_ml_txt": Path("data/MDS Solutions/ml_argmax_int_encourage_8d_rotated.txt"),
        "weighted_nonmetric_txt": Path("data/MDS Solutions/rotated_encourage_8d_onto_norm7.txt"),
        "weighted_ml_txt": Path("data/MDS Solutions/ml_encourage_8d_rotated.txt"),
    },
]

GPT4O_ENCOURAGE_MATRIX = Path("output/encourage_middle_360/chatgpt_encourage_middle_360_similarity_matrix.csv")
GPT4O_ENCOURAGE_RAW = Path("output/encourage_middle_360/raw_responses.jsonl.gz")
GPT4O_ENCOURAGE_SIM_CSV = Path("output/encourage_middle_360/similarities.csv")


def make_seed(base_seed: int, *parts: int) -> int:
    """Derive an independent 32-bit unsigned integer seed from hierarchical indices."""
    return int(np.random.SeedSequence([base_seed, *parts]).generate_state(1)[0])


def compute_metric_stress1(d_obs: np.ndarray, dissim_obs: np.ndarray) -> float:
    """Compute scale-invariant Kruskal Stress-1 for metric MDS over observed pairs."""
    denom_dissim = float(np.dot(dissim_obs, dissim_obs))
    alpha = float(np.dot(d_obs, dissim_obs) / denom_dissim) if denom_dissim > 0 else 1.0
    denom_d = max(float(np.dot(d_obs, d_obs)), 1e-12)
    return float(np.sqrt(np.sum((d_obs - alpha * dissim_obs) ** 2) / denom_d))


def compute_nonmetric_primary_stress1(
    d_obs: np.ndarray, groups: list[np.ndarray]
) -> tuple[float, np.ndarray]:
    """Compute Kruskal Stress-1 and disparities under primary tie handling."""
    order = np.concatenate([g[np.argsort(d_obs[g])] if len(g) > 1 else g for g in groups])
    dhat_sorted = isotonic_regression(d_obs[order]).x
    dhat_obs = np.empty_like(d_obs)
    dhat_obs[order] = dhat_sorted
    denom_d = max(float(np.dot(d_obs, d_obs)), 1e-12)
    stress1 = float(np.sqrt(np.sum((d_obs - dhat_obs) ** 2) / denom_d))
    return stress1, dhat_obs


def _smacof_guttman_step(
    X: np.ndarray,
    V_pinv: np.ndarray,
    obs_i: np.ndarray,
    obs_j: np.ndarray,
    d_obs: np.ndarray,
    dhat_obs: np.ndarray,
) -> np.ndarray:
    """Perform one weighted SMACOF Guttman majorization update and center X."""
    n = X.shape[0]
    ratio = np.where(d_obs > 1e-12, dhat_obs / np.maximum(d_obs, 1e-12), 0.0)
    B = np.zeros((n, n), dtype=float)
    B[obs_i, obs_j] = -ratio
    B[obs_j, obs_i] = -ratio
    B[np.arange(n), np.arange(n)] = -B.sum(axis=1)
    X_new = V_pinv @ (B @ X)
    X_new -= X_new.mean(axis=0)
    return X_new


def fit_weighted_smacof(
    mean_sim: np.ndarray,
    mask: np.ndarray,
    mode: str,
    n_components: int = N_DIMENSIONS,
    n_init: int = 10,
    max_iter: int = 10000,
    eps: float = 1e-6,
    metric_warmup: int = 50,
    mds_seed: int = 0,
    init_X: np.ndarray | None = None,
) -> dict:
    """Fit 8D weighted metric or nonmetric SMACOF with missing-pair weights set to 0."""
    if mode not in ("metric", "nonmetric"):
        raise ValueError(f"Unsupported SMACOF mode: {mode}")

    n = mean_sim.shape[0]
    W = mask.astype(float)
    np.fill_diagonal(W, 0.0)
    V = -W
    V[np.arange(n), np.arange(n)] = W.sum(axis=1)
    V_pinv = np.linalg.pinv(V)

    obs_i, obs_j = np.where(np.triu(mask, 1))
    obs_sim = mean_sim[obs_i, obs_j]
    n_obs = len(obs_i)

    dissim_metric = 9.0 - obs_sim
    metric_norm = np.sqrt(np.sum(dissim_metric ** 2))
    dhat_metric = dissim_metric * (np.sqrt(n_obs) / metric_norm) if metric_norm > 0 else dissim_metric.copy()

    dissim_nonmetric = 10.0 - obs_sim
    _, counts_u = np.unique(dissim_nonmetric, return_counts=True)
    base_order = np.argsort(dissim_nonmetric, kind="mergesort")
    groups = np.split(base_order, np.cumsum(counts_u)[:-1])

    if init_X is not None:
        init_configs: list[tuple[int, np.ndarray]] = [(0, init_X.astype(float, copy=True))]
    else:
        init_seeds = np.random.SeedSequence(mds_seed).spawn(n_init)
        init_configs = [
            (init_idx, np.random.default_rng(child_seed).normal(size=(n, n_components)))
            for init_idx, child_seed in enumerate(init_seeds)
        ]

    best_overall_X: np.ndarray | None = None
    best_overall_stress = np.inf
    best_overall_init = -1
    best_overall_iter = 0

    for init_idx, X in init_configs:
        X = X - X.mean(axis=0)

        if init_X is None and mode == "nonmetric" and metric_warmup > 0:
            for _ in range(metric_warmup):
                d_obs = euclidean_distances(X)[obs_i, obs_j]
                X = _smacof_guttman_step(X, V_pinv, obs_i, obs_j, d_obs, dhat_metric)

        best_run_X = X.copy()
        best_run_stress = np.inf
        best_run_iter = 0
        old_stress: float | None = None

        for it in range(max_iter):
            d_obs = euclidean_distances(X)[obs_i, obs_j]
            if mode == "metric":
                stress1 = compute_metric_stress1(d_obs, dissim_metric)
                dhat_step = dhat_metric
            else:
                stress1, dhat_obs = compute_nonmetric_primary_stress1(d_obs, groups)
                norm_dhat = float(np.sqrt(np.sum(dhat_obs ** 2)))
                dhat_step = dhat_obs * (np.sqrt(n_obs) / norm_dhat) if norm_dhat > 0 else dhat_obs

            if stress1 < best_run_stress:
                best_run_stress = stress1
                best_run_X = X.copy()
                best_run_iter = it

            if old_stress is not None and abs(old_stress - stress1) < eps and it > 5:
                break
            old_stress = stress1
            X = _smacof_guttman_step(X, V_pinv, obs_i, obs_j, d_obs, dhat_step)
        else:
            d_obs = euclidean_distances(X)[obs_i, obs_j]
            stress1 = (
                compute_metric_stress1(d_obs, dissim_metric)
                if mode == "metric"
                else compute_nonmetric_primary_stress1(d_obs, groups)[0]
            )
            if stress1 < best_run_stress:
                best_run_stress = stress1
                best_run_X = X.copy()
                best_run_iter = max_iter

        if best_run_stress < best_overall_stress:
            best_overall_stress = best_run_stress
            best_overall_X = best_run_X
            best_overall_init = init_idx
            best_overall_iter = best_run_iter

    assert best_overall_X is not None
    final_d_obs = euclidean_distances(best_overall_X)[obs_i, obs_j]
    return {
        "X": best_overall_X,
        "stress1_objective": float(best_overall_stress),
        "stress1_metric": float(compute_metric_stress1(final_d_obs, dissim_metric)),
        "stress1_nonmetric_primary": float(compute_nonmetric_primary_stress1(final_d_obs, groups)[0]),
        "best_init": int(best_overall_init),
        "n_iter": int(best_overall_iter),
    }


def fit_metric_init_nonmetric_smacof(
    mean_sim: np.ndarray,
    mask: np.ndarray,
    n_components: int = N_DIMENSIONS,
    n_init_metric: int = 5,
    max_iter: int = 10000,
    eps: float = 1e-6,
    metric_seed: int = 0,
    nonmetric_seed: int = 1,
) -> dict:
    """Fit 8D metric SMACOF first, then initialize nonmetric SMACOF (primary ties) from it."""
    metric_res = fit_weighted_smacof(
        mean_sim=mean_sim,
        mask=mask,
        mode="metric",
        n_components=n_components,
        n_init=n_init_metric,
        max_iter=max_iter,
        eps=eps,
        mds_seed=metric_seed,
    )
    return fit_weighted_smacof(
        mean_sim=mean_sim,
        mask=mask,
        mode="nonmetric",
        n_components=n_components,
        n_init=1,
        max_iter=max_iter,
        eps=eps,
        metric_warmup=0,
        mds_seed=nonmetric_seed,
        init_X=metric_res["X"],
    )


def fit_ml_mds(
    mean_sim: np.ndarray,
    cnts: np.ndarray,
    mask: np.ndarray,
    n_components: int = N_DIMENSIONS,
    n_init: int = 5,
    max_iter: int = 10000,
    mds_seed: int = 0,
) -> dict:
    """Fit 8D Maximum-Likelihood MDS (Nosofsky et al., 2018, Eqs. 3-4) via L-BFGS-B."""
    n = mean_sim.shape[0]
    obs_i, obs_j = np.where(np.triu(mask, 1))
    obs_sim = mean_sim[obs_i, obs_j]
    w_obs = cnts[obs_i, obs_j].astype(float)

    dissim_metric = 9.0 - obs_sim
    dissim_nonmetric = 10.0 - obs_sim
    _, counts_u = np.unique(dissim_nonmetric, return_counts=True)
    base_order = np.argsort(dissim_nonmetric, kind="mergesort")
    groups = np.split(base_order, np.cumsum(counts_u)[:-1])

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        u = params[0]
        X = params[1:].reshape(n, n_components)
        D = euclidean_distances(X)
        d_obs = D[obs_i, obs_j]
        resid = (u - d_obs) - obs_sim
        loss = 0.5 * float(np.sum(w_obs * resid ** 2))
        grad_u = float(np.sum(w_obs * resid))

        m_off = np.where(d_obs > 1e-12, (w_obs * resid) / np.maximum(d_obs, 1e-12), 0.0)
        M = np.zeros((n, n), dtype=float)
        M[obs_i, obs_j] = m_off
        M[obs_j, obs_i] = m_off
        M[np.arange(n), np.arange(n)] = -M.sum(axis=1)
        grad_X = M @ X
        return loss, np.concatenate([[grad_u], grad_X.ravel()])

    init_seeds = np.random.SeedSequence(mds_seed).spawn(n_init)
    best_X: np.ndarray | None = None
    best_u = 9.0
    best_loss = np.inf
    best_init = -1
    best_iter = 0

    for init_idx, child_seed in enumerate(init_seeds):
        rng = np.random.default_rng(child_seed)
        X0 = rng.normal(scale=2.0, size=(n, n_components))
        X0 -= X0.mean(axis=0)
        p0 = np.concatenate([[9.0], X0.ravel()])
        res = minimize(
            obj_and_grad,
            p0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-6},
        )
        if res.fun < best_loss:
            best_loss = float(res.fun)
            best_u = float(res.x[0])
            best_X = res.x[1:].reshape(n, n_components)
            best_X = best_X - best_X.mean(axis=0)
            best_init = init_idx
            best_iter = int(res.nit)

    assert best_X is not None
    final_d_obs = euclidean_distances(best_X)[obs_i, obs_j]
    resid_final = (best_u - final_d_obs) - obs_sim
    denom_d = max(float(np.sum(w_obs * final_d_obs ** 2)), 1e-12)
    stress1_ml = float(np.sqrt(np.sum(w_obs * resid_final ** 2) / denom_d))
    return {
        "X": best_X,
        "stress1_objective": stress1_ml,
        "stress1_metric": float(compute_metric_stress1(final_d_obs, dissim_metric)),
        "stress1_nonmetric_primary": float(compute_nonmetric_primary_stress1(final_d_obs, groups)[0]),
        "best_init": int(best_init),
        "n_iter": int(best_iter),
    }


def rotate_orthogonal_procrustes(solution: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonally rotate/reflect `solution` onto `target` with dimension-equalized alignment.

    Each non-constant column of `target` is standardized (mean 0, unit variance) during
    alignment so all target dimensions receive equal weight when solving for the orthogonal
    rotation matrix. The dimension-wise scaling is then discarded and only the pure
    orthogonal rotation is applied, strictly preserving all pairwise Euclidean distances.
    """
    centered = np.asarray(solution, dtype=float) - np.mean(solution, axis=0)
    tgt = np.asarray(target, dtype=float) - np.mean(target, axis=0)
    col_std = tgt.std(axis=0, ddof=0)
    nonzero = col_std > 1e-12
    tgt_eq = np.zeros_like(tgt)
    tgt_eq[:, nonzero] = tgt[:, nonzero] / col_std[nonzero]

    rotation, _ = orthogonal_procrustes(
        tgt_eq / np.linalg.norm(tgt_eq),
        centered / np.linalg.norm(centered),
    )
    rotated = centered @ rotation.T
    if not np.allclose(pdist(solution), pdist(rotated), rtol=1e-6, atol=1e-8):
        raise AssertionError("Orthogonal Procrustes rotation altered pairwise distances")
    return rotated


def subsample_similarity_matrix(
    trials: np.ndarray,
    pct: int,
    sample_seed: int,
    n_rocks: int = N_ROCKS,
    max_attempts: int = 1000,
) -> dict:
    """Subsample individual trial ratings without replacement and average per pair."""
    total_trials = len(trials)
    n_ratings = int(round(total_trials * pct / 100.0))
    rng = np.random.default_rng(sample_seed)
    n_attempts = 1 if n_ratings == total_trials else max_attempts

    for attempt in range(1, n_attempts + 1):
        sub = trials if n_ratings == total_trials else trials[rng.choice(total_trials, size=n_ratings, replace=False)]
        sums = np.zeros((n_rocks, n_rocks), dtype=float)
        cnts = np.zeros((n_rocks, n_rocks), dtype=int)
        rock_a = sub[:, 0].astype(int)
        rock_b = sub[:, 1].astype(int)
        np.add.at(sums, (rock_a, rock_b), sub[:, 2])
        np.add.at(cnts, (rock_a, rock_b), 1)
        sums = sums + sums.T
        cnts = cnts + cnts.T
        mask = cnts > 0
        min_row_degree = int(mask.sum(axis=1).min())
        if min_row_degree < 1:
            continue
        if connected_components(mask, directed=False)[0] != 1:
            continue

        mean_sim = np.zeros((n_rocks, n_rocks), dtype=float)
        mean_sim[mask] = sums[mask] / cnts[mask]
        n_filled_pairs = int(np.triu(mask, 1).sum())
        total_pairs = n_rocks * (n_rocks - 1) // 2
        return {
            "mean_sim": mean_sim,
            "cnts": cnts,
            "mask": mask,
            "n_ratings": n_ratings,
            "n_filled_pairs": n_filled_pairs,
            "pct_filled_pairs": 100.0 * n_filled_pairs / total_pairs,
            "min_row_degree": min_row_degree,
            "is_connected": True,
            "resample_attempts": attempt,
        }

    raise RuntimeError(f"Failed to sample a connected matrix at pct={pct}% within {max_attempts} attempts")


def subsample_dense_pairs(
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_sim: np.ndarray,
    pct: int,
    sample_seed: int,
    n_rocks: int = N_ROCKS,
    max_attempts: int = 1000,
) -> dict:
    """Subsample `pct`% of all 64,620 unique rock pairs without replacement, enforcing connectivity."""
    total_pairs = len(pair_sim)
    n_keep = int(round(total_pairs * pct / 100.0))
    rng = np.random.default_rng(sample_seed)
    n_attempts = 1 if n_keep == total_pairs else max_attempts

    for attempt in range(1, n_attempts + 1):
        if n_keep == total_pairs:
            sel_i, sel_j, sel_s = pair_i, pair_j, pair_sim
        else:
            idx = rng.choice(total_pairs, size=n_keep, replace=False)
            sel_i, sel_j, sel_s = pair_i[idx], pair_j[idx], pair_sim[idx]

        mask = np.zeros((n_rocks, n_rocks), dtype=bool)
        mask[sel_i, sel_j] = True
        mask[sel_j, sel_i] = True
        min_row_degree = int(mask.sum(axis=1).min())
        if min_row_degree < 1:
            continue
        if connected_components(mask, directed=False)[0] != 1:
            continue

        mean_sim = np.zeros((n_rocks, n_rocks), dtype=float)
        mean_sim[sel_i, sel_j] = sel_s
        mean_sim[sel_j, sel_i] = sel_s
        return {
            "mean_sim": mean_sim,
            "cnts": mask.astype(int),
            "mask": mask,
            "n_ratings": n_keep,
            "n_filled_pairs": n_keep,
            "pct_filled_pairs": 100.0 * n_keep / total_pairs,
            "min_row_degree": min_row_degree,
            "is_connected": True,
            "resample_attempts": attempt,
        }

    raise RuntimeError(f"Failed to sample a connected matrix at pct={pct}% within {max_attempts} attempts")


def simulate_noisy_gpt4o_trials(
    human_trials: np.ndarray,
    rock_ids: list[str],
    temperature: float,
    seed: int,
    raw_jsonl_gz: Path = GPT4O_ENCOURAGE_RAW,
    sim_csv: Path = GPT4O_ENCOURAGE_SIM_CSV,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Draw 117,645 integer ratings from temperature-scaled GPT-4o logprobs on the human trial pairs."""
    n = len(rock_ids)
    n_pairs = n * (n - 1) // 2
    idx_map = {rid: i for i, rid in enumerate(rock_ids)}
    sim_df = pd.read_csv(sim_csv)

    lps_by_idx = load_logprob_matrix_from_raw(raw_jsonl_gz, n_pairs)
    scaled = lps_by_idx / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)

    vals = np.arange(1, 10, dtype=float)
    mu = probs @ vals
    var_w = (probs @ (vals ** 2)) - mu ** 2
    within_sd = float(np.sqrt(np.mean(var_w)))
    between_sd = float(np.std(mu, ddof=1))
    theo_stats = {
        "temperature": float(temperature),
        "within_sd": within_sd,
        "between_sd": between_sd,
        "snr": between_sd / within_sd,
        "mean_rating": float(mu.mean()),
    }

    r1 = sim_df["Rock1"].map(idx_map).to_numpy(dtype=int)
    r2 = sim_df["Rock2"].map(idx_map).to_numpy(dtype=int)
    pair_idx = sim_df["index"].to_numpy(dtype=int)
    a, b = np.minimum(r1, r2), np.maximum(r1, r2)
    probs_flat = np.zeros((n * n, 9), dtype=float)
    probs_flat[a * n + b] = probs[pair_idx]
    probs_flat[b * n + a] = probs[pair_idx]

    rng = np.random.default_rng(seed)
    rock_a = human_trials[:, 0].astype(int)
    rock_b = human_trials[:, 1].astype(int)
    keys = rock_a * n + rock_b
    cdf = np.cumsum(probs_flat[keys], axis=1)
    cdf[:, -1] = 1.0
    drawn = (np.argmax(rng.random(len(keys))[:, None] < cdf, axis=1) + 1).astype(float)
    sim_trials = np.column_stack([rock_a, rock_b, drawn])

    order = np.argsort(keys)
    _, idx, cnts = np.unique(keys[order], return_index=True, return_counts=True)
    r_s = drawn[order]
    vars_emp = [np.var(r_s[s : s + c], ddof=1) for s, c in zip(idx, cnts) if c >= 2]
    emp_within_sd = float(np.sqrt(np.mean(vars_emp)))
    emp_between_sd = float(np.sqrt(max(float(np.var(drawn, ddof=1)) - float(np.mean(vars_emp)), 0.0)))
    emp_stats = {
        "n_trials": int(len(sim_trials)),
        "emp_within_sd": emp_within_sd,
        "emp_between_sd": emp_between_sd,
        "emp_snr": emp_between_sd / emp_within_sd if emp_within_sd > 0 else 0.0,
        "emp_mean": float(drawn.mean()),
        "emp_total_sd": float(np.std(drawn, ddof=1)),
    }
    return sim_trials, {"theoretical": theo_stats, "empirical": emp_stats}


def run_mds_subsample_task(
    pct: int,
    rep: int,
    sample_fn,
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
    """Fit requested MDS mode(s) for one (pct, rep) subsample, rotate onto 7 dims, and save."""
    sample_seed = make_seed(base_seed, pct, rep)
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
            sub = sample_fn(pct, sample_seed)

        mds_seed = make_seed(base_seed, MODE_IDS[mode], pct, rep)
        t0 = time.perf_counter()

        if mode == "ml":
            res = fit_ml_mds(
                mean_sim=sub["mean_sim"],
                cnts=sub["cnts"],
                mask=sub["mask"],
                n_components=N_DIMENSIONS,
                n_init=n_init,
                max_iter=max_iter,
                mds_seed=mds_seed,
            )
        elif mode == "metric":
            res = fit_weighted_smacof(
                mean_sim=sub["mean_sim"],
                mask=sub["mask"],
                mode="metric",
                n_components=N_DIMENSIONS,
                n_init=n_init,
                max_iter=max_iter,
                eps=eps,
                mds_seed=mds_seed,
            )
        elif mode == "nonmetric":
            metric_seed = make_seed(base_seed, MODE_IDS["metric"], pct, rep)
            res = fit_metric_init_nonmetric_smacof(
                mean_sim=sub["mean_sim"],
                mask=sub["mask"],
                n_components=N_DIMENSIONS,
                n_init_metric=n_init,
                max_iter=max_iter,
                eps=eps,
                metric_seed=metric_seed,
                nonmetric_seed=mds_seed,
            )
        else:
            raise ValueError(f"Unsupported mode={mode}")

        elapsed = time.perf_counter() - t0
        rotated = rotate_orthogonal_procrustes(res["X"], target_8d)
        mds_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rotated, index=rock_ids, columns=[f"Dim {d + 1}" for d in range(N_DIMENSIONS)]).to_csv(
            mds_path, index_label="Rock"
        )

        dim_corrs = {
            col: float(np.corrcoef(rotated[:, d], ratings_arr[:, d])[0, 1])
            for d, col in enumerate(DIM_SUMMARY_COLS)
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
            "n_init": int(1 if mode == "nonmetric" else n_init),
            "best_init": int(res["best_init"]),
            "n_iter": int(res["n_iter"]),
            "stress1_objective": float(res["stress1_objective"]),
            "stress1_metric": float(res["stress1_metric"]),
            "stress1_nonmetric_primary": float(res["stress1_nonmetric_primary"]),
            "dist_r_vs_published_human": float(np.corrcoef(pdist(rotated), pub_human_pdist)[0, 1]),
            **dim_corrs,
            "mean_r_dims1_6": float(np.mean([dim_corrs[c] for c in DIM_SUMMARY_COLS[:6]])),
            "mean_r_dims1_7": float(np.mean(list(dim_corrs.values()))),
            "elapsed_sec": float(elapsed),
            "mds_file": mds_path.as_posix(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out_rows.append(meta)

    return out_rows


def save_mds_summaries(all_rows: list[dict], output_dir: Path) -> pd.DataFrame:
    """Save per-mode `summary.csv` and combined `summary_all.csv`."""
    combined = (
        pd.DataFrame(all_rows)[SUMMARY_COLUMNS]
        .sort_values(["mds_mode", "pct", "rep"])
        .reset_index(drop=True)
    )
    combined.to_csv(output_dir / "summary_all.csv", index=False)
    for mode, grp in combined.groupby("mds_mode"):
        grp.sort_values(["pct", "rep"]).reset_index(drop=True).to_csv(output_dir / mode / "summary.csv", index=False)
    return combined


def _cmd_vlm(args: argparse.Namespace) -> None:
    rock_ids, ratings_df, target_8d = load_rock_table(TARGET_DIM_COLUMNS, N_DIMENSIONS, ROCKS_TABLE_PATH)
    ratings_arr = ratings_df.to_numpy(dtype=float)
    pub_human = np.loadtxt(PUBLISHED_HUMAN_MDS_PATH)
    iu = np.triu_indices(N_ROCKS, 1)

    if args.rating_type == "weighted":
        for idx, (name, kind, sim_csv, out_ml_txt, _) in enumerate(VLM_WEIGHTED_MODELS):
            if not sim_csv.exists():
                print(f"{name:24s} | skipped (missing {sim_csv})")
                continue
            out_nm_txt = out_ml_txt.with_name(out_ml_txt.name.replace("ml_", "nonmetric_", 1))
            S = load_similarity_matrix(kind, sim_csv, rock_ids)
            mask = ~np.isnan(S)
            np.fill_diagonal(mask, False)

            if args.method in ("ml", "both") and not (args.only_missing and out_ml_txt.exists()):
                t0 = time.perf_counter()
                res = fit_ml_mds(
                    mean_sim=np.where(mask, S, 0.0),
                    cnts=mask.astype(int),
                    mask=mask,
                    n_components=N_DIMENSIONS,
                    n_init=args.n_init,
                    max_iter=args.max_iter,
                    mds_seed=args.seed + idx,
                )
                rotated = rotate_orthogonal_procrustes(res["X"], target_8d)
                out_ml_txt.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(out_ml_txt, rotated, fmt="%.8f")
                valid = mask[iu]
                s_obs = S[iu][valid]
                d_new = euclidean_distances(rotated)[iu][valid]
                slope, intercept = np.polyfit(-d_new, s_obs, 1)
                pct_var = 100.0 * (1.0 - np.sum((s_obs - (intercept - slope * d_new)) ** 2) / np.sum((s_obs - s_obs.mean()) ** 2))
                r_dims = [float(np.corrcoef(rotated[:, d], ratings_arr[:, d])[0, 1]) for d in range(len(TARGET_DIM_COLUMNS))]
                r_pub = float(np.corrcoef(pdist(rotated), pdist(pub_human))[0, 1])
                print(
                    f"{name:24s} [ML] | saved -> {out_ml_txt} | {time.perf_counter() - t0:.1f}s (iter={res['n_iter']}) | "
                    f"%Var(sim)={pct_var:.2f}% | r_pub={r_pub:.4f} | mean_r7={np.mean(r_dims):.4f}",
                    flush=True,
                )

            if args.method in ("nonmetric", "both") and not (args.only_missing and out_nm_txt.exists()):
                t0 = time.perf_counter()
                res_nm = fit_metric_init_nonmetric_smacof(
                    mean_sim=np.where(mask, S, 0.0),
                    mask=mask,
                    n_components=N_DIMENSIONS,
                    n_init_metric=args.n_init,
                    max_iter=args.max_iter,
                    eps=args.eps,
                    metric_seed=args.seed + idx,
                    nonmetric_seed=args.seed + 100 + idx,
                )
                rotated_nm = rotate_orthogonal_procrustes(res_nm["X"], target_8d)
                out_nm_txt.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(out_nm_txt, rotated_nm, fmt="%.8f")
                r_dims = [float(np.corrcoef(rotated_nm[:, d], ratings_arr[:, d])[0, 1]) for d in range(len(TARGET_DIM_COLUMNS))]
                print(
                    f"{name:24s} [NM] | saved -> {out_nm_txt} | {time.perf_counter() - t0:.1f}s | "
                    f"stress1={res_nm['stress1_nonmetric_primary']:.5f} | mean_r7={np.mean(r_dims):.4f}",
                    flush=True,
                )
        return

    # Argmax-integer extraction + nonmetric and/or ML-MDS
    idx_map = {rid: i for i, rid in enumerate(rock_ids)}
    for idx, run in enumerate(ARGMAX_INT_RUNS):
        if args.only_missing and run["out_matrix_csv"].exists():
            S = pd.read_csv(run["out_matrix_csv"], header=None).to_numpy(dtype=float)
        else:
            sim_df = pd.read_csv(run["sim_csv"])
            ratings_by_idx, stats = extract_argmax_int_from_raw(run["raw_jsonl_gz"])
            argmax_int = sim_df["index"].map(ratings_by_idx).to_numpy(dtype=int)
            i_arr = sim_df["Rock1"].map(idx_map).to_numpy(dtype=int)
            j_arr = sim_df["Rock2"].map(idx_map).to_numpy(dtype=int)
            S = np.full((N_ROCKS, N_ROCKS), np.nan, dtype=float)
            np.fill_diagonal(S, 9.0)
            S[i_arr, j_arr] = argmax_int.astype(float)
            S[j_arr, i_arr] = argmax_int.astype(float)
            pairs_out = sim_df.rename(columns={"ChatGPT Rating": "ChatGPT Weighted Rating"}).copy()
            pairs_out["ChatGPT Argmax Int Rating"] = argmax_int
            pairs_out.to_csv(run["out_pairs_csv"], index=False)
            np.savetxt(run["out_matrix_csv"], S, delimiter=",", fmt="%d")
            print(f"[{run['slug']}] Extracted {stats['n_records']:,} argmax-int pairs (ties={stats['n_exact_ties_at_max']:,})", flush=True)

        mask = (~np.eye(N_ROCKS, dtype=bool)) & np.isfinite(S)
        if args.method in ("nonmetric", "both"):
            if args.only_missing and run["out_nonmetric_txt"].exists():
                print(f"[{run['slug']}] Skipping nonmetric argmax-int MDS (already exists: {run['out_nonmetric_txt']})")
            else:
                res = fit_metric_init_nonmetric_smacof(
                    mean_sim=S,
                    mask=mask,
                    n_components=N_DIMENSIONS,
                    n_init_metric=args.n_init,
                    max_iter=args.max_iter,
                    eps=args.eps,
                    metric_seed=args.seed + idx,
                    nonmetric_seed=args.seed + 100 + idx,
                )
                rotated = rotate_orthogonal_procrustes(res["X"], target_8d)
                np.savetxt(run["out_nonmetric_txt"], rotated, fmt="%.8f")
                print(f"[{run['slug']}] Saved nonmetric argmax-int MDS -> {run['out_nonmetric_txt']} (stress1={res['stress1_nonmetric_primary']:.5f})")

        if args.method in ("ml", "both"):
            if args.only_missing and run["out_ml_txt"].exists():
                print(f"[{run['slug']}] Skipping ML argmax-int MDS (already exists: {run['out_ml_txt']})")
            else:
                res = fit_ml_mds(
                    mean_sim=np.where(mask, S, 0.0),
                    cnts=mask.astype(int),
                    mask=mask,
                    n_components=N_DIMENSIONS,
                    n_init=args.n_init,
                    max_iter=args.max_iter,
                    mds_seed=args.seed + idx,
                )
                rotated = rotate_orthogonal_procrustes(res["X"], target_8d)
                np.savetxt(run["out_ml_txt"], rotated, fmt="%.8f")
                print(f"[{run['slug']}] Saved ML argmax-int MDS -> {run['out_ml_txt']} (stress1={res['stress1_objective']:.5f})")


def _cmd_subsample(args: argparse.Namespace) -> None:
    rock_ids, ratings_df, target_8d = load_rock_table(TARGET_DIM_COLUMNS, N_DIMENSIONS, ROCKS_TABLE_PATH)
    ratings_arr = ratings_df.to_numpy(dtype=float)
    pub_human_pdist = pdist(np.loadtxt(PUBLISHED_HUMAN_MDS_PATH))

    default_dirs = {
        "human": Path("output/human_mds_subsampling"),
        "gpt4o": Path("output/gpt4o_mds_subsampling"),
        "gpt4o-noisy": Path(f"output/gpt4o_noisy_T{args.temperature:.1f}_subsampling"),
    }
    output_dir = args.output_dir or default_dirs[args.source]
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "human":
        trials = load_human_trials(SIMILARITY_DATA_DIR)
        sample_fn = lambda pct, s: subsample_similarity_matrix(trials, pct=pct, sample_seed=s)
    elif args.source == "gpt4o":
        S = pd.read_csv(GPT4O_ENCOURAGE_MATRIX, header=None).to_numpy(dtype=float)
        iu_i, iu_j = np.triu_indices(N_ROCKS, 1)
        pair_sim = S[iu_i, iu_j]
        sample_fn = lambda pct, s: subsample_dense_pairs(iu_i, iu_j, pair_sim, pct=pct, sample_seed=s)
    elif args.source == "gpt4o-noisy":
        trials_npy = output_dir / "simulated_trials.npy"
        if not args.force and trials_npy.exists():
            sim_trials = np.load(trials_npy)
        else:
            human_trials = load_human_trials(SIMILARITY_DATA_DIR)
            sim_trials, stats = simulate_noisy_gpt4o_trials(human_trials, rock_ids, args.temperature, args.seed)
            np.save(trials_npy, sim_trials)
            (output_dir / "simulation_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        sample_fn = lambda pct, s: subsample_similarity_matrix(sim_trials, pct=pct, sample_seed=s)
    else:
        raise ValueError(f"Unknown source={args.source}")

    modes = ("ml", "nonmetric") if args.mds_mode == "both" else (args.mds_mode,)
    tasks = [(pct, rep) for pct in sorted(args.pcts) for rep in range(args.n_reps)]
    print(f"Running {args.source} MDS subsampling: {len(tasks)} subsamples x {modes} -> {output_dir}", flush=True)

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(run_mds_subsample_task)(
            pct=pct,
            rep=rep,
            sample_fn=sample_fn,
            rock_ids=rock_ids,
            ratings_arr=ratings_arr,
            target_8d=target_8d,
            pub_human_pdist=pub_human_pdist,
            output_dir=output_dir,
            base_seed=args.seed,
            n_init=args.n_init,
            max_iter=args.max_iter,
            eps=args.eps,
            modes=modes,
            force=args.force,
        )
        for pct, rep in tasks
    )
    all_rows = [row for batch in results for row in batch]
    save_mds_summaries(all_rows, output_dir)
    print(f"Saved {len(all_rows)} MDS summaries -> {output_dir / 'summary_all.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_vlm = sub.add_parser("vlm", help="Fit 8D MDS to full-data 360-rock VLM similarity matrices")
    p_vlm.add_argument("--rating-type", choices=("weighted", "argmax-int"), default="weighted")
    p_vlm.add_argument("--method", choices=("ml", "nonmetric", "both"), default="ml")
    p_vlm.add_argument("--n-init", type=int, default=10)
    p_vlm.add_argument("--max-iter", type=int, default=10000)
    p_vlm.add_argument("--eps", type=float, default=1e-6)
    p_vlm.add_argument("--seed", type=int, default=42)
    p_vlm.add_argument("--only-missing", action="store_true")

    p_sub = sub.add_parser("subsample", help="Subsample 10%%-100%% similarity data and fit rotated 8D MDS spaces")
    p_sub.add_argument("--source", choices=("human", "gpt4o", "gpt4o-noisy"), required=True)
    p_sub.add_argument("--mds-mode", choices=("metric", "nonmetric", "ml", "both"), default="both")
    p_sub.add_argument("--temperature", type=float, default=5.5)
    p_sub.add_argument("--output-dir", type=Path, default=None)
    p_sub.add_argument("--pcts", type=int, nargs="+", default=list(range(10, 101, 10)))
    p_sub.add_argument("--n-reps", type=int, default=10)
    p_sub.add_argument("--n-init", type=int, default=5)
    p_sub.add_argument("--max-iter", type=int, default=10000)
    p_sub.add_argument("--eps", type=float, default=1e-6)
    p_sub.add_argument("--n-jobs", type=int, default=-1)
    p_sub.add_argument("--seed", type=int, default=42)
    p_sub.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "vlm":
        _cmd_vlm(args)
    elif args.command == "subsample":
        _cmd_subsample(args)


if __name__ == "__main__":
    main()
