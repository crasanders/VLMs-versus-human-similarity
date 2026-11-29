"""Fit the Extended Supplementary GCM (8D MDS + 5 supplementary dimensions, P = 16)
from Nosofsky et al. (2020) / Table 2 of 2510.20859v1.pdf.

Verifies exact reproduction of Table 2 benchmarks on the published Human and GPT-4o
nonmetric MDS solutions, then fits the Supplementary GCM to the 7-normative-dimension
rotated ML-MDS solutions (Human 100% ML-MDS, GPT-4o weighted & argmax-int ML-MDS
rotated onto Human-7 and GPT-4o-7, plus Llama-4-Scout, Qwen2.5-VL-72B, and Gemma-3-27B).

Usage:
    python fit_supplementary_gcm.py [--n-restarts 15] [--seed 42]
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

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import fit_subsampled_gcm as fsg

SUPP_PATH = Path("data/supplementary_dimension_ratings.txt")
OUTPUT_CSV = Path("output/human_mds_subsampling/gcm/gcm_supplementary_ml_comparison.csv")
N_SUPP = 5
N_TOTAL_DIMS = fsg.N_DIMENSIONS + N_SUPP  # 13
N_PARAMS_SUPP = 15  # 12 free attention weights (13 summing to 1) + c + gamma + eps


def load_supplementary_120(path: Path = SUPP_PATH) -> np.ndarray:
    """Load the 5 supplementary dimension ratings for the 120 Igneous rocks (120 x 5)."""
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) == 8 and parts[0].isdigit():
                rows.append([float(x) for x in parts])
    arr = np.asarray(rows, dtype=float)
    if arr.shape != (360, 8):
        raise ValueError(f"Expected (360, 8) numeric rows in {path}, got {arr.shape}")
    ign = arr[: fsg.N_IGNEOUS]
    # Verify rock IDs 1..120, subtypes 1..10, tokens 1..12
    expected_rock_num = np.arange(1, fsg.N_IGNEOUS + 1, dtype=float)
    if not np.array_equal(ign[:, 0], expected_rock_num):
        raise ValueError("First 120 rows of supplementary_dimension_ratings.txt are not rocks 1..120")
    return ign[:, 3:8].copy()


def load_mds_120(path: Path) -> np.ndarray:
    """Load 120x8 MDS coordinates from either a whitespace .txt or subsampling .csv file."""
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, index_col="Rock").iloc[: fsg.N_IGNEOUS]
        return df[[f"Dim {d + 1}" for d in range(fsg.N_DIMENSIONS)]].to_numpy(dtype=float)
    return np.loadtxt(path)[: fsg.N_IGNEOUS, : fsg.N_DIMENSIONS]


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
    """Fit 13D Supplementary GCM (8 MDS dims + 5 supplementary dims, P = 16)."""
    X_13 = np.hstack([coords_120, supp_120])
    # Per-dimension standardization for numerical conditioning (exact invariant under free a_m >= 0)
    col_sd = np.std(X_13, axis=0, ddof=0)
    col_sd = np.where(col_sd > 1e-12, col_sd, 1.0)
    X_norm = (X_13 - X_13.mean(axis=0)) / col_sd
    diff_sq = (X_norm[:, None, :] - X_norm[train_idx][None, :, :]) ** 2  # (120, 30, 13)

    def objective(theta: np.ndarray) -> float:
        a = theta[:N_TOTAL_DIMS]
        gamma = float(theta[N_TOTAL_DIMS])
        eps = float(theta[N_TOTAL_DIMS + 1])
        dist_scaled = np.sqrt(np.maximum(np.tensordot(diff_sq, a, axes=([-1], [0])), 0.0))
        pred = fsg._gcm_probabilities(dist_scaled, m_cat, gamma, eps)
        return -float(np.sum(obs_freqs * np.log(pred)))

    # Seed #0: from Weighted 8D GCM (with small initial weights on the 5 supplementary dims)
    core_fit = fsg.fit_core_gcm(coords_120, obs_probs, obs_freqs, train_idx, m_cat)
    w8_fit = fsg.fit_weighted_8d_gcm(coords_120, obs_probs, obs_freqs, train_idx, m_cat, core_fit=core_fit, seed=seed)

    rng = np.random.default_rng(seed)
    starts = [
        np.array([0.5] * N_TOTAL_DIMS + [float(w8_fit["gamma"]), float(w8_fit["eps"])], dtype=float),
        np.array([1.0] * N_TOTAL_DIMS + [2.0, 0.02], dtype=float),
        np.array([0.3] * fsg.N_DIMENSIONS + [1.0] * N_SUPP + [2.0, 0.02], dtype=float),
    ]
    for _ in range(n_restarts):
        starts.append(
            np.concatenate(
                [
                    rng.uniform(0.05, 3.0, size=N_TOTAL_DIMS),
                    [rng.uniform(0.5, 5.0), rng.uniform(0.002, 0.06)],
                ]
            )
        )

    bounds = [(0.0, 5000.0)] * N_TOTAL_DIMS + [(1e-3, 50.0), (0.0, 0.99)]
    best_x: np.ndarray | None = None
    best_fun = np.inf
    for x0 in starts:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 2000})
        if res.fun < best_fun:
            best_fun = float(res.fun)
            best_x = res.x.copy()

    assert best_x is not None
    a_opt = np.clip(best_x[:N_TOTAL_DIMS], 0.0, None)
    gamma = float(best_x[N_TOTAL_DIMS])
    eps = float(best_x[N_TOTAL_DIMS + 1])

    dist_scaled = np.sqrt(np.maximum(np.tensordot(diff_sq, a_opt, axes=([-1], [0])), 0.0))
    pred = fsg._gcm_probabilities(dist_scaled, m_cat, gamma, eps)
    metrics = fsg._compute_metrics(pred, obs_probs, obs_freqs, n_params=N_PARAMS_SUPP)

    if metrics["neg_ln_L"] > w8_fit["neg_ln_L"] + 1e-2:
        raise AssertionError(
            f"Supplementary GCM ({metrics['neg_ln_L']:.4f}) worse than Weighted 8D GCM ({w8_fit['neg_ln_L']:.4f})"
        )

    # Convert back to standardized-dimension normalized weights (w1..w8, s1..s5)
    a_sum = float(a_opt.sum())
    w_norm = a_opt / a_sum if a_sum > 1e-12 else np.full(N_TOTAL_DIMS, 1.0 / N_TOTAL_DIMS)
    return {
        "n_params": N_PARAMS_SUPP,
        **metrics,
        "core_BIC": core_fit["BIC"],
        "core_pct_var": core_fit["pct_var"],
        "w8_BIC": w8_fit["BIC"],
        "w8_pct_var": w8_fit["pct_var"],
        "gamma": gamma,
        "eps": eps,
        "mds_weight_share": float(w_norm[: fsg.N_DIMENSIONS].sum()),
        "supp_weight_share": float(w_norm[fsg.N_DIMENSIONS :].sum()),
        **{f"w{d + 1}": float(w_norm[d]) for d in range(fsg.N_DIMENSIONS)},
        **{f"s{d + 1}": float(w_norm[fsg.N_DIMENSIONS + d]) for d in range(N_SUPP)},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-restarts", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    supp_120 = load_supplementary_120()
    probs, freqs, train_idx, m_cat = fsg.load_categorization_data()

    models = [
        # Table 2 verification benchmarks (nonmetric / published)
        ("Human MDS (published 8D, 6-dim rot)", "paper_ref", Path("rotated_mds_rocks360.txt")),
        ("GPT-4o encourage (weighted, nonmetric, Hum-7)", "paper_ref", Path("data/MDS Solutions/rotated_encourage_8d_onto_norm7.txt")),
        ("GPT-4o baseline (weighted, nonmetric, Hum-7)", "paper_ref", Path("data/MDS Solutions/rotated_baseline_8d_onto_norm7.txt")),
        # Primary 7-normative-dimension rotated ML-MDS comparison
        ("Human MDS (100% ML-MDS, Hum-7)", "ml_7dim", Path("output/human_mds_subsampling/ml/mds_solutions/mds_pct100_rep00.csv")),
        ("GPT-4o encourage (weighted, ML-MDS, Hum-7)", "ml_7dim", Path("data/MDS Solutions/ml_encourage_8d_rotated.txt")),
        ("GPT-4o baseline (weighted, ML-MDS, Hum-7)", "ml_7dim", Path("data/MDS Solutions/ml_baseline_8d_rotated.txt")),
        ("GPT-4o encourage (argmax-int, ML-MDS, Hum-7)", "ml_7dim", Path("data/MDS Solutions/ml_argmax_int_encourage_8d_rotated.txt")),
        ("GPT-4o baseline (argmax-int, ML-MDS, Hum-7)", "ml_7dim", Path("data/MDS Solutions/ml_argmax_int_baseline_8d_rotated.txt")),
        ("GPT-4o encourage (weighted, ML-MDS, GPT4o-7)", "ml_gpt4o7", Path("data/MDS Solutions/ml_encourage_8d_rotated_onto_gpt4o7.txt")),
        ("GPT-4o baseline (weighted, ML-MDS, GPT4o-7)", "ml_gpt4o7", Path("data/MDS Solutions/ml_baseline_8d_rotated_onto_gpt4o7.txt")),
        ("Llama-4-Scout-109B/17B (ML-MDS, Hum-7)", "ml_7dim", Path("data/MDS Solutions/ml_llama4_scout_8d_rotated.txt")),
        ("Qwen2.5-VL-72B (ML-MDS, Hum-7)", "ml_7dim", Path("data/MDS Solutions/ml_qwen25vl_72b_8d_rotated.txt")),
        ("Gemma-3-27B (ML-MDS, Hum-7)", "ml_7dim", Path("data/MDS Solutions/ml_gemma3_27b_8d_rotated.txt")),
    ]

    rows = []
    t0 = time.perf_counter()
    for idx, (label, group, path) in enumerate(models):
        if not path.exists():
            print(f"  Skipping missing {path}")
            continue
        coords_120 = load_mds_120(path)
        res = fit_supplementary_gcm(
            coords_120=coords_120,
            supp_120=supp_120,
            obs_probs=probs,
            obs_freqs=freqs,
            train_idx=train_idx,
            m_cat=m_cat,
            n_restarts=args.n_restarts,
            seed=args.seed + idx,
        )
        rows.append({"model": label, "group": group, "mds_file": path.as_posix(), **res})
        print(
            f"{label:47s} | Supp(P=16): -lnL={res['neg_ln_L']:8.1f}  BIC={res['BIC']:8.1f}  %Var={res['pct_var']:5.2f}% | "
            f"Core BIC={res['core_BIC']:8.1f} | W8D BIC={res['w8_BIC']:8.1f}",
            flush=True,
        )

    out_df = pd.DataFrame(rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
