"""Fit the Generalized Context Model (GCM; Nosofsky, 1991) to human schematic-face
classification data (Experiment 1A, All Subjects, N_i = 160 trials/face,
N_obs = 34 * 160 = 5,440) across all four 4D nonmetric MDS spaces:
  - Human MDS (Nosofsky, 1991, Table A1)
  - GPT-4o (output/face_mds_gpt4o/gpt4o_mds.csv)
  - GPT-6 Luna (Decisions) (output/face_mds_decisions/decisions_mds.csv)
  - Jev (output/face_mds/jev_mds.csv)

Uses Nosofsky (1991) Equations 1-5 & Appendix B probit decision rule:
    P(C_1 | i) = Phi((sum_{j in C_1} s_ij - sum_{j in C_2} s_ij - b) / (sqrt(10) * sigma))
with s_ij = exp(-d_ij), fitted via the same multinomial negative log-likelihood
(-sum f_ij ln p_ij) and L-BFGS-B + Nelder-Mead optimization pipeline as fit_gcm.py:
  - Core GCM (P = 3): free parameters c, b, sigma (equal attention weights w_m = 1/4, sum_m w_m = 1)
  - Weighted 4D GCM (P = 6): free parameters c, b, sigma, and 3 free attention weights
    (w_1..w_4 >= 0, sum_m w_m = 1), seeded from the Core GCM solution.

Usage:
    python fast_model_face_gcm.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

TABLE_A1_FILE = Path("data/nosofsky1991_table_a1.csv")
TABLE_1_FILE = Path("data/nosofsky1991_table_1.csv")
OUTPUT_DIR = Path("output/face_mds")

N_DIMENSIONS = 4
N_TRIALS_ALL = 160  # Experiment 1A All Subjects: 80 subjects x 2 transfer blocks
CAT1_EXEMPLARS = [1, 2, 3, 4, 5]   # Category 1 training exemplars
CAT2_EXEMPLARS = [6, 7, 8, 9, 10]  # Category 2 training exemplars

MODEL_SOURCES: list[tuple[str, str, Path | None, list[str]]] = [
    ("Human MDS", "human", None, ["MDS_1", "MDS_2", "MDS_3", "MDS_4"]),
    ("GPT-4o", "gpt4o", Path("output/face_mds_gpt4o/gpt4o_mds.csv"), ["GPT4o_MDS_1", "GPT4o_MDS_2", "GPT4o_MDS_3", "GPT4o_MDS_4"]),
    ("GPT-6 Luna (Decisions)", "decisions", Path("output/face_mds_decisions/decisions_mds.csv"), ["Decisions_MDS_1", "Decisions_MDS_2", "Decisions_MDS_3", "Decisions_MDS_4"]),
    ("Jev", "jev", Path("output/face_mds/jev_mds.csv"), ["Jev_MDS_1", "Jev_MDS_2", "Jev_MDS_3", "Jev_MDS_4"]),
]


def load_face_data() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load all 34 faces, observed All-Subjects P(C1|i), and (34, 4) coords per model."""
    table_a1 = pd.read_csv(TABLE_A1_FILE)
    table_1 = pd.read_csv(TABLE_1_FILE)
    df = table_a1.merge(table_1, on="Face")
    face_ids = df["Face"].astype(int).to_numpy()

    coords_by_key: dict[str, np.ndarray] = {}
    for _, key, csv_path, cols in MODEL_SOURCES:
        if csv_path is None:
            coords_by_key[key] = df[cols].to_numpy(dtype=float)
            continue
        mds_32 = pd.read_csv(csv_path).set_index("Face")
        use_cols = cols if all(c in mds_32.columns for c in cols) else [f"GPT4o_MDS_{d + 1}" for d in range(N_DIMENSIONS)]
        # Expand 32 unique faces to all 34 faces (Face 26 = Face 11, Face 30 = Face 18)
        rows = []
        for face_id in face_ids:
            lookup_id = 11 if face_id == 26 else (18 if face_id == 30 else int(face_id))
            row = mds_32.loc[lookup_id]
            rows.append([float(row[col]) for col in use_cols])
        coords_by_key[key] = np.asarray(rows, dtype=float)
    return df, coords_by_key


def probit_gcm_probabilities(
    dist_mat: np.ndarray,
    cat1_idx: np.ndarray,
    cat2_idx: np.ndarray,
    b: float,
    sigma: float,
) -> np.ndarray:
    """Compute P(C1 | i) from scaled distances using Nosofsky (1991) Eq. 4."""
    sim = np.exp(-dist_mat)
    sum_s1 = np.sum(sim[:, cat1_idx], axis=1)
    sum_s2 = np.sum(sim[:, cat2_idx], axis=1)
    n_exemplars = len(cat1_idx) + len(cat2_idx)  # 10
    z = (sum_s1 - sum_s2 - b) / (np.sqrt(n_exemplars) * max(sigma, 1e-12))
    return np.clip(ndtr(z), 1e-15, 1.0 - 1e-15)


def multinomial_nll(pred_pc1: np.ndarray, obs_freqs: np.ndarray) -> float:
    """Compute -sum(f_i1 ln p_i1 + f_i2 ln(1 - p_i1)), matching fit_gcm.py."""
    pred_2col = np.column_stack([pred_pc1, 1.0 - pred_pc1])
    return -float(np.sum(obs_freqs * np.log(np.clip(pred_2col, 1e-15, 1.0))))


def compute_metrics(
    pred_pc1: np.ndarray,
    obs_pc1: np.ndarray,
    obs_freqs: np.ndarray,
    n_params: int,
) -> dict[str, float]:
    """Compute -ln L, BIC, %Var (1 - SSE/SST), SSE, and Pearson r."""
    neg_ll = multinomial_nll(pred_pc1, obs_freqs)
    bic = 2.0 * neg_ll + float(n_params) * float(np.log(float(obs_freqs.sum())))
    sse = float(np.sum((pred_pc1 - obs_pc1) ** 2))
    sst = float(np.sum((obs_pc1 - obs_pc1.mean()) ** 2))
    return {
        "neg_ln_L": neg_ll,
        "BIC": bic,
        "pct_var": 100.0 * (1.0 - sse / sst),
        "SSE": sse,
        "r": float(np.corrcoef(pred_pc1, obs_pc1)[0, 1]),
    }


def fit_core_face_gcm(
    coords: np.ndarray,
    obs_pc1: np.ndarray,
    obs_freqs: np.ndarray,
    cat1_idx: np.ndarray,
    cat2_idx: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Fit Core GCM (P=3: c, b, sigma) via multi-start L-BFGS-B + Nelder-Mead."""
    train_idx = np.concatenate([cat1_idx, cat2_idx])
    c1_local = np.arange(len(cat1_idx))
    c2_local = np.arange(len(cat1_idx), len(train_idx))

    dist_raw = np.sqrt(np.sum((coords[:, None, :] - coords[train_idx][None, :, :]) ** 2, axis=-1))
    d_scale = float(np.mean(dist_raw[dist_raw > 0]))
    dist_norm = dist_raw / d_scale

    def objective(theta: np.ndarray) -> float:
        c_norm, b, sigma = theta
        if c_norm <= 0.0 or sigma <= 1e-5 or not (-5.0 <= b <= 5.0):
            return 1e12
        pred = probit_gcm_probabilities(c_norm * dist_norm, c1_local, c2_local, b, sigma)
        return multinomial_nll(pred, obs_freqs)

    starts = [
        np.array([c0, b0, s0], dtype=float)
        for c0 in (0.5, 1.5, 3.0, 6.0)
        for b0 in (-0.2, 0.0, 0.2)
        for s0 in (0.15, 0.35, 0.8)
    ]
    bounds = [(1e-4, 100.0), (-5.0, 5.0), (1e-4, 10.0)]

    best_x: np.ndarray | None = None
    best_fun = np.inf
    for x0 in starts:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-12, "maxiter": 1000})
        if res.fun < best_fun:
            best_fun, best_x = float(res.fun), res.x.copy()
    assert best_x is not None

    res_nm = minimize(objective, best_x, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 5000})
    if res_nm.fun < best_fun:
        best_fun, best_x = float(res_nm.fun), res_nm.x.copy()

    c_norm, b, sigma = float(best_x[0]), float(best_x[1]), float(best_x[2])
    pred_pc1 = probit_gcm_probabilities(c_norm * dist_norm, c1_local, c2_local, b, sigma)
    metrics = compute_metrics(pred_pc1, obs_pc1, obs_freqs, n_params=3)
    return {
        "gcm_model": "Core",
        "n_params": 3,
        **metrics,
        # Parameterize Core GCM with equal weights w_m = 1/D (sum_m w_m = 1) so c is on the
        # exact same scale as Weighted 4D GCM: c_core * sqrt(sum_m (1/D) * dx^2) = (c_norm/d_scale) * dist_raw
        "c": float(np.sqrt(N_DIMENSIONS)) * c_norm / d_scale,
        "c_norm": c_norm,
        "d_scale": d_scale,
        "b": b,
        "sigma": sigma,
        "w1_EH": 0.25,
        "w2_ES": 0.25,
        "w3_NL": 0.25,
        "w4_MH": 0.25,
        "pred_pc1": pred_pc1,
    }


def fit_weighted_face_gcm(
    coords: np.ndarray,
    obs_pc1: np.ndarray,
    obs_freqs: np.ndarray,
    cat1_idx: np.ndarray,
    cat2_idx: np.ndarray,
    core_fit: dict[str, float | np.ndarray],
    seed: int = 42,
) -> dict[str, float | np.ndarray]:
    """Fit Weighted 4D GCM (P=6: c, b, sigma, w1..w4 summing to 1) via L-BFGS-B + Nelder-Mead.

    Uses the exact fit_gcm.py parameterization a_m = c_norm^2 * w_m >= 0, seeded from Core GCM.
    """
    train_idx = np.concatenate([cat1_idx, cat2_idx])
    c1_local = np.arange(len(cat1_idx))
    c2_local = np.arange(len(cat1_idx), len(train_idx))

    diff_sq = (coords[:, None, :] - coords[train_idx][None, :, :]) ** 2
    dist_raw = np.sqrt(np.sum(diff_sq, axis=-1))
    d_scale = float(np.mean(dist_raw[dist_raw > 0]))
    diff_sq_norm = diff_sq / (d_scale ** 2)

    def objective(theta: np.ndarray) -> float:
        a = theta[:N_DIMENSIONS]
        b = float(theta[N_DIMENSIONS])
        sigma = float(theta[N_DIMENSIONS + 1])
        if np.any(a < 0.0) or sigma <= 1e-5 or not (-5.0 <= b <= 5.0):
            return 1e12
        dist_scaled = np.sqrt(np.maximum(np.tensordot(diff_sq_norm, a, axes=([-1], [0])), 0.0))
        pred = probit_gcm_probabilities(dist_scaled, c1_local, c2_local, b, sigma)
        return multinomial_nll(pred, obs_freqs)

    a_core = float(np.clip(float(core_fit["c_norm"]) ** 2, 0.0, 1000.0))
    starts = [
        np.array([a_core] * N_DIMENSIONS + [float(core_fit["b"]), float(core_fit["sigma"])], dtype=float),
        np.array([1.0] * N_DIMENSIONS + [0.1, 0.3], dtype=float),
        np.array([5.0] * N_DIMENSIONS + [0.1, 0.3], dtype=float),
        np.array([10.0] * N_DIMENSIONS + [0.1, 0.35], dtype=float),
    ]
    rng = np.random.default_rng(seed)
    for _ in range(25):
        rand_c2 = rng.uniform(0.5, 40.0)
        rand_w = rng.dirichlet(np.ones(N_DIMENSIONS))
        rand_a = rand_c2 * rand_w
        starts.append(np.concatenate([rand_a, [rng.uniform(-0.4, 0.4), rng.uniform(0.1, 0.9)]]))

    bounds = [(0.0, 10000.0)] * N_DIMENSIONS + [(-5.0, 5.0), (1e-4, 10.0)]
    best_x: np.ndarray | None = None
    best_fun = np.inf
    for x0 in starts:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-12, "maxiter": 1000})
        if res.fun < best_fun:
            best_fun, best_x = float(res.fun), res.x.copy()
    assert best_x is not None

    # Nelder-Mead refinement (matching fit_gcm.py), respecting non-negativity bounds
    res_nm = minimize(objective, best_x, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 8000})
    if res_nm.fun < best_fun:
        best_fun, best_x = float(res_nm.fun), res_nm.x.copy()

    a_opt = np.clip(best_x[:N_DIMENSIONS], 0.0, None)
    b = float(best_x[N_DIMENSIONS])
    sigma = float(best_x[N_DIMENSIONS + 1])
    dist_scaled = np.sqrt(np.maximum(np.tensordot(diff_sq_norm, a_opt, axes=([-1], [0])), 0.0))
    pred_pc1 = probit_gcm_probabilities(dist_scaled, c1_local, c2_local, b, sigma)
    metrics = compute_metrics(pred_pc1, obs_pc1, obs_freqs, n_params=6)

    if metrics["neg_ln_L"] > float(core_fit["neg_ln_L"]) + 1e-3:
        raise AssertionError("Weighted 4D GCM failed nesting invariant vs. Core GCM")

    a_sum = float(a_opt.sum())
    weights = a_opt / a_sum if a_sum > 1e-12 else np.full(N_DIMENSIONS, 1.0 / N_DIMENSIONS)
    return {
        "gcm_model": "Weighted 4D",
        "n_params": 6,
        **metrics,
        "c": float(np.sqrt(a_sum)) / d_scale,
        "c_norm": float(np.sqrt(a_sum)),
        "d_scale": d_scale,
        "b": b,
        "sigma": sigma,
        "w1_EH": float(weights[0]),
        "w2_ES": float(weights[1]),
        "w3_NL": float(weights[2]),
        "w4_MH": float(weights[3]),
        "pred_pc1": pred_pc1,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, coords_by_key = load_face_data()

    face_ids = df["Face"].astype(int).to_numpy()
    cat1_idx = np.where(np.isin(face_ids, CAT1_EXEMPLARS))[0]
    cat2_idx = np.where(np.isin(face_ids, CAT2_EXEMPLARS))[0]

    obs_pc1 = df["Exp1A_All_Obs_PC1"].to_numpy(dtype=float)
    f1 = np.rint(N_TRIALS_ALL * obs_pc1).astype(int)
    obs_freqs = np.column_stack([f1, N_TRIALS_ALL - f1])

    summary_rows: list[dict[str, object]] = []
    pred_df = pd.DataFrame({"Face": face_ids, "Exp1A_All_Obs_PC1": obs_pc1})

    for label, key, _, _ in MODEL_SOURCES:
        coords = coords_by_key[key]
        core_fit = fit_core_face_gcm(coords, obs_pc1, obs_freqs, cat1_idx, cat2_idx)
        weighted_fit = fit_weighted_face_gcm(coords, obs_pc1, obs_freqs, cat1_idx, cat2_idx, core_fit=core_fit)

        pred_df[f"{key}_core_pred_pc1"] = np.round(np.asarray(core_fit["pred_pc1"]), 4)
        pred_df[f"{key}_weighted_pred_pc1"] = np.round(np.asarray(weighted_fit["pred_pc1"]), 4)

        for fit in (core_fit, weighted_fit):
            summary_rows.append(
                {
                    "Model": label,
                    "GCM": fit["gcm_model"],
                    "P": fit["n_params"],
                    "Dataset": "All Subjects",
                    "N_trials_per_face": N_TRIALS_ALL,
                    "c": fit["c"],
                    "b": fit["b"],
                    "sigma": fit["sigma"],
                    "w1_EH": fit["w1_EH"],
                    "w2_ES": fit["w2_ES"],
                    "w3_NL": fit["w3_NL"],
                    "w4_MH": fit["w4_MH"],
                    "neg_ln_L": fit["neg_ln_L"],
                    "BIC": fit["BIC"],
                    "pct_var": fit["pct_var"],
                    "SSE": fit["SSE"],
                    "r": fit["r"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = OUTPUT_DIR / "gcm_summary.csv"
    pred_path = OUTPUT_DIR / "gcm_predictions.csv"
    summary_df.to_csv(summary_path, index=False)
    pred_df.to_csv(pred_path, index=False)

    print("\n=== Experiment 2 Face GCM Fits (All Subjects, N_obs = 5,440) ===")
    cols = ["Model", "GCM", "P", "BIC", "pct_var", "c", "b", "sigma", "w1_EH", "w2_ES", "w3_NL", "w4_MH"]
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved summary to {summary_path}")
    print(f"Saved predictions to {pred_path}")


if __name__ == "__main__":
    main()
