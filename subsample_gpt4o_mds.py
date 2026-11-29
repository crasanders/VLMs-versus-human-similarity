"""Subsample GPT-4o (encourage_middle, weighted avg) pairwise rock similarities (10%-100%)
and fit 8D ML-MDS and metric-initialized 8D Nonmetric SMACOF solutions, rotated onto
the 7 normative human dimensions (including x').

Mirrors `subsample_human_mds.py`:
- Percentages: 10%, 20%, ..., 100% of all 64,620 unique rock pairs (10 replicates/step).
- Connectivity constraint: min row degree >= 1 and single connected component.
- MDS modes:
    * `ml`:        8D Gaussian ML-MDS (Nosofsky et al., 2018), best of `n_init` restarts, max_iter=10000.
    * `nonmetric`: 8D Nonmetric SMACOF (primary ties, max_iter=10000), initialized from
                   converged 8D Metric SMACOF (best of `n_init` restarts, max_iter=10000).
- Rotation: orthogonal Procrustes onto the 7 z-scored normative human dimensions
  (Lightness, Grain Size, Roughness, Shininess, Organization, Munsell Chroma, x')
  from `data/360_rocks_table.csv`, preserving all pairwise Euclidean distances.

Usage:
    python subsample_gpt4o_mds.py [--n-init 5] [--max-iter 10000] [--n-jobs -1] [--seed 42]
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
import json
import time
from pathlib import Path

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist

import subsample_human_mds as shm

GPT4O_SIM_MATRIX_PATH = Path("output/encourage_middle_360/chatgpt_encourage_middle_360_similarity_matrix.csv")
DEFAULT_OUTPUT_DIR = Path("output/gpt4o_mds_subsampling")
N_TOTAL_PAIRS = shm.N_ROCKS * (shm.N_ROCKS - 1) // 2


def load_gpt4o_pairs(sim_matrix_path: Path = GPT4O_SIM_MATRIX_PATH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the 360x360 GPT-4o similarity matrix as upper-triangle (rock_a, rock_b, sim) arrays."""
    S = pd.read_csv(sim_matrix_path, header=None).to_numpy(dtype=float)
    if S.shape != (shm.N_ROCKS, shm.N_ROCKS):
        raise ValueError(f"Expected {(shm.N_ROCKS, shm.N_ROCKS)} in {sim_matrix_path}, got {S.shape}")
    iu_i, iu_j = np.triu_indices(shm.N_ROCKS, 1)
    vals = S[iu_i, iu_j]
    if np.isnan(vals).any():
        raise ValueError(f"Found NaNs in upper triangle of {sim_matrix_path}")
    return iu_i.astype(int), iu_j.astype(int), vals.astype(float)


def subsample_dense_pairs(
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_sim: np.ndarray,
    pct: int,
    sample_seed: int,
    n_rocks: int = shm.N_ROCKS,
    max_attempts: int = 1000,
) -> dict:
    """Subsample `pct`% of the 64,620 unique pairs without replacement, enforcing connectivity."""
    total_pairs = len(pair_sim)
    n_keep = int(round(total_pairs * pct / 100.0))
    if not (1 <= n_keep <= total_pairs):
        raise ValueError(f"Invalid n_keep={n_keep} for pct={pct}")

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
        n_comp, _ = connected_components(mask, directed=False)
        if n_comp != 1:
            continue

        mean_sim = np.zeros((n_rocks, n_rocks), dtype=float)
        mean_sim[sel_i, sel_j] = sel_s
        mean_sim[sel_j, sel_i] = sel_s
        cnts = mask.astype(int)

        return {
            "mean_sim": mean_sim,
            "cnts": cnts,
            "mask": mask,
            "n_ratings": n_keep,
            "n_filled_pairs": n_keep,
            "pct_filled_pairs": 100.0 * n_keep / total_pairs,
            "min_row_degree": min_row_degree,
            "is_connected": True,
            "resample_attempts": attempt,
        }

    raise RuntimeError(f"Failed to sample a connected matrix at pct={pct}% within {max_attempts} attempts")


def run_single_pair(
    pct: int,
    rep: int,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_sim: np.ndarray,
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
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            out_rows.append(meta)
            continue

        if sub is None:
            sub = subsample_dense_pairs(pair_i, pair_j, pair_sim, pct=pct, sample_seed=sample_seed)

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
            # Metric SMACOF initialization on the exact same subsample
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim-matrix", type=Path, default=GPT4O_SIM_MATRIX_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mds-mode", choices=("ml", "nonmetric", "both"), default="both")
    parser.add_argument("--pcts", type=int, nargs="+", default=list(range(10, 101, 10)))
    parser.add_argument("--n-reps", type=int, default=10)
    parser.add_argument("--n-init", type=int, default=5, help="Random restarts per fit (default: 5)")
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modes = ("ml", "nonmetric") if args.mds_mode == "both" else (args.mds_mode,)

    pair_i, pair_j, pair_sim = load_gpt4o_pairs(args.sim_matrix)
    rock_ids, ratings_df, target_8d = shm.load_rock_table(shm.ROCKS_TABLE_PATH)
    ratings_arr = ratings_df.to_numpy(dtype=float)
    pub_human_pdist = pdist(np.loadtxt(shm.PUBLISHED_HUMAN_MDS_PATH))

    tasks = [(pct, rep) for pct in sorted(args.pcts) for rep in range(args.n_reps)]
    print(
        f"Running GPT-4o encourage_middle subsampling: {len(tasks)} (pct, rep) pairs x {modes} "
        f"(n_init={args.n_init}, max_iter={args.max_iter}, n_jobs={args.n_jobs})",
        flush=True,
    )
    t0 = time.perf_counter()
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(run_single_pair)(
            pct=pct,
            rep=rep,
            pair_i=pair_i,
            pair_j=pair_j,
            pair_sim=pair_sim,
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
    elapsed = time.perf_counter() - t0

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

    print(f"\nCompleted {len(all_rows)} GPT-4o MDS fits in {elapsed:.1f}s -> {args.output_dir / 'summary_all.csv'}")
    for mode in modes:
        sub_m = combined[combined["mds_mode"] == mode]
        agg = sub_m.groupby("pct")[["stress1_objective", "mean_r_dims1_6", "r_x_prime", "n_iter"]].mean()
        print(f"\n=== GPT-4o {mode.upper()} Summary by % ===")
        print(agg.round(4).to_string())


if __name__ == "__main__":
    main()
