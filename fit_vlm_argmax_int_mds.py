"""Extract argmax-integer GPT-4o similarity ratings, fit 8D nonmetric MDS, and fit GCMs.

For both 360-rock GPT-4o runs (baseline and encourage_middle):
1. Stream `raw_responses.jsonl.gz` and extract each pair's highest-probability integer
   rating in {"1", ..., "9"} from `top_logprobs` (single token, no synonym summing;
   exact logprob ties broken by API `top_logprobs` order).
2. Save per-pair CSV (`similarities_argmax_int.csv`) and symmetric 360x360 matrix CSV.
3. Fit 8D metric SMACOF (best of `n_init` restarts, `max_iter=10000`) to obtain initial
   coordinates, then fit 8D nonmetric SMACOF with primary tie handling (`max_iter=10000`).
4. Orthogonally Procrustes-rotate onto the 7 normative human dimensions (including `x'`)
   in `data/360_rocks_table.csv` and save to `data/MDS Solutions/`.
5. Fit Core GCM (P=3) and Weighted 8D GCM (P=10) on the 120-rock Igneous coverage task,
   compare against weighted-average GPT-4o and published Human benchmarks, and update
   `output/human_mds_subsampling/gcm/gcm_benchmarks.csv`.

Usage:
    python fit_vlm_argmax_int_mds.py [--n-init 10] [--max-iter 10000] [--seed 42]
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

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

import fit_subsampled_gcm as fsg
import subsample_human_mds as shm

VALID_DIGITS = {str(d): d for d in range(1, 10)}

RUNS = [
    {
        "slug": "baseline",
        "label": "GPT-4o (baseline, argmax-int nonmetric)",
        "weighted_label": "GPT-4o (baseline)",
        "raw_jsonl_gz": Path("output/baseline_360/raw_responses.jsonl.gz"),
        "sim_csv": Path("output/baseline_360/similarities.csv"),
        "out_pairs_csv": Path("output/baseline_360/similarities_argmax_int.csv"),
        "out_matrix_csv": Path("output/baseline_360/chatgpt_360_argmax_int_similarity_matrix.csv"),
        "out_mds_txt": Path("data/MDS Solutions/nonmetric_argmax_int_baseline_8d_rotated.txt"),
        "out_ml_mds_txt": Path("data/MDS Solutions/ml_argmax_int_baseline_8d_rotated.txt"),
        "weighted_mds_txt": Path("data/MDS Solutions/rotated_baseline_8d_onto_norm7.txt"),
        "weighted_ml_mds_txt": Path("data/MDS Solutions/ml_baseline_8d_rotated.txt"),
    },
    {
        "slug": "encourage",
        "label": "GPT-4o (encourage middle, argmax-int nonmetric)",
        "weighted_label": "GPT-4o (encourage middle)",
        "raw_jsonl_gz": Path("output/encourage_middle_360/raw_responses.jsonl.gz"),
        "sim_csv": Path("output/encourage_middle_360/similarities.csv"),
        "out_pairs_csv": Path("output/encourage_middle_360/similarities_argmax_int.csv"),
        "out_matrix_csv": Path("output/encourage_middle_360/chatgpt_encourage_middle_360_argmax_int_similarity_matrix.csv"),
        "out_mds_txt": Path("data/MDS Solutions/nonmetric_argmax_int_encourage_8d_rotated.txt"),
        "out_ml_mds_txt": Path("data/MDS Solutions/ml_argmax_int_encourage_8d_rotated.txt"),
        "weighted_mds_txt": Path("data/MDS Solutions/rotated_encourage_8d_onto_norm7.txt"),
        "weighted_ml_mds_txt": Path("data/MDS Solutions/ml_encourage_8d_rotated.txt"),
    },
]


def extract_argmax_int_from_raw(raw_jsonl_gz: Path) -> tuple[dict[int, int], dict[str, int]]:
    """Extract highest-probability valid digit token ('1'-'9') per pair index from raw_responses.jsonl.gz."""
    ratings: dict[int, int] = {}
    stats = {
        "n_records": 0,
        "n_exact_ties_at_max": 0,
        "n_diff_from_sampled": 0,
        "n_stripped_fallback": 0,
        "n_missing_digit": 0,
    }

    with gzip.open(raw_jsonl_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            idx = int(rec["index"])
            choice = rec["response"]["choices"][0]
            top_lps = choice["logprobs"]["content"][0]["top_logprobs"]
            sampled = str(choice["message"]["content"]).strip()

            digit_entries: list[tuple[int, float]] = []
            for entry in top_lps:
                tok = entry["token"]
                if tok in VALID_DIGITS:
                    digit_entries.append((VALID_DIGITS[tok], float(entry["logprob"])))

            if not digit_entries:
                for entry in top_lps:
                    tok = str(entry["token"]).strip()
                    if tok in VALID_DIGITS:
                        digit_entries.append((VALID_DIGITS[tok], float(entry["logprob"])))
                if digit_entries:
                    stats["n_stripped_fallback"] += 1

            if not digit_entries:
                stats["n_missing_digit"] += 1
                raise ValueError(f"No valid digit token 1-9 found in top_logprobs for index={idx} in {raw_jsonl_gz}")

            # Python's max() returns the first element achieving the maximum -> breaks exact ties by API order.
            best_digit, best_lp = max(digit_entries, key=lambda item: item[1])
            n_at_max = sum(1 for _, lp in digit_entries if lp == best_lp)
            if n_at_max > 1:
                stats["n_exact_ties_at_max"] += 1
            if sampled != str(best_digit):
                stats["n_diff_from_sampled"] += 1

            ratings[idx] = best_digit
            stats["n_records"] += 1

    return ratings, stats


def build_argmax_similarity_matrix(
    run: dict,
    rock_ids: list[str],
) -> tuple[np.ndarray, dict[str, object]]:
    """Extract argmax-int ratings, verify alignment, save CSVs, and return symmetric 360x360 matrix."""
    n = len(rock_ids)
    idx_map = {rid: i for i, rid in enumerate(rock_ids)}

    sim_df = pd.read_csv(run["sim_csv"])
    expected_pairs = n * (n - 1) // 2
    if len(sim_df) != expected_pairs:
        raise ValueError(f"Expected {expected_pairs} rows in {run['sim_csv']}, got {len(sim_df)}")

    ratings_by_idx, stats = extract_argmax_int_from_raw(run["raw_jsonl_gz"])
    if len(ratings_by_idx) != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} unique indices in {run['raw_jsonl_gz']}, got {len(ratings_by_idx)}"
        )

    argmax_vals = sim_df["index"].map(ratings_by_idx)
    if argmax_vals.isna().any():
        raise ValueError(f"Missing argmax ratings for some indices in {run['sim_csv']}")
    argmax_int = argmax_vals.to_numpy(dtype=int)

    r1 = sim_df["Rock1"].map(idx_map)
    r2 = sim_df["Rock2"].map(idx_map)
    if r1.isna().any() or r2.isna().any():
        raise ValueError(f"Unmapped rock IDs in {run['sim_csv']}")
    i_arr = r1.to_numpy(dtype=int)
    j_arr = r2.to_numpy(dtype=int)

    S = np.full((n, n), np.nan, dtype=float)
    np.fill_diagonal(S, 9.0)
    S[i_arr, j_arr] = argmax_int.astype(float)
    S[j_arr, i_arr] = argmax_int.astype(float)
    if np.isnan(S).any():
        raise ValueError(f"NaNs remain in constructed 360x360 matrix for {run['slug']}")

    # Save per-pair CSV and 360x360 headerless matrix CSV
    pairs_out = sim_df.rename(columns={"ChatGPT Rating": "ChatGPT Weighted Rating"}).copy()
    pairs_out["ChatGPT Argmax Int Rating"] = argmax_int
    shm.atomic_write_dataframe(pairs_out, run["out_pairs_csv"], index=False)
    np.savetxt(run["out_matrix_csv"], S, delimiter=",", fmt="%d")

    weighted_vals = sim_df["ChatGPT Rating"].to_numpy(dtype=float)
    human_vals = sim_df["Human Rating"].to_numpy(dtype=float)
    valid_h = ~np.isnan(human_vals)
    r_vs_weighted = float(np.corrcoef(argmax_int, weighted_vals)[0, 1])
    r_vs_human = float(np.corrcoef(argmax_int[valid_h], human_vals[valid_h])[0, 1])
    r_weighted_vs_human = float(np.corrcoef(weighted_vals[valid_h], human_vals[valid_h])[0, 1])

    val_counts = {str(k): int(np.sum(argmax_int == k)) for k in range(1, 10)}
    meta = {
        **stats,
        "mean_argmax_int": float(np.mean(argmax_int)),
        "sd_argmax_int": float(np.std(argmax_int, ddof=1)),
        "mean_weighted": float(np.mean(weighted_vals)),
        "r_pairs_argmax_vs_weighted": r_vs_weighted,
        "r_pairs_argmax_vs_human": r_vs_human,
        "r_pairs_weighted_vs_human": r_weighted_vs_human,
        "counts_1_to_9": val_counts,
    }
    return S, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-init", type=int, default=10, help="Random restarts for metric/ML MDS (default: 10)")
    parser.add_argument("--max-iter", type=int, default=10000, help="Max iterations (default: 10000)")
    parser.add_argument("--eps", type=float, default=1e-6, help="Stress-1 convergence tolerance (default: 1e-6)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    parser.add_argument(
        "--mds-method",
        choices=("nonmetric", "ml", "both"),
        default="both",
        help="Which 8D MDS method(s) to fit on argmax-int matrices (default: both)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rock_ids, ratings_df, target_8d = shm.load_rock_table(shm.ROCKS_TABLE_PATH)
    ratings_arr = ratings_df.to_numpy(dtype=float)
    pub_human = np.loadtxt(shm.PUBLISHED_HUMAN_MDS_PATH)
    probs, freqs, train_idx, m_cat = fsg.load_categorization_data()

    comparison_rows = []

    for idx, run in enumerate(RUNS):
        if args.mds_method == "ml" and run["out_matrix_csv"].exists():
            print(f"\n=== [{run['slug']}] Loading existing argmax-int matrix {run['out_matrix_csv']} ===", flush=True)
            S = pd.read_csv(run["out_matrix_csv"], header=None).to_numpy(dtype=float)
            extract_meta = None
        else:
            print(f"\n=== [{run['slug']}] Extracting argmax-int ratings from {run['raw_jsonl_gz']} ===", flush=True)
            t0 = time.perf_counter()
            S, extract_meta = build_argmax_similarity_matrix(run, rock_ids)
            t_ext = time.perf_counter() - t0
            print(
                f"  Extracted {extract_meta['n_records']:,} pairs in {t_ext:.1f}s | "
                f"ties_at_max={extract_meta['n_exact_ties_at_max']:,} | "
                f"diff_from_sampled={extract_meta['n_diff_from_sampled']:,} | "
                f"mean={extract_meta['mean_argmax_int']:.3f} (vs weighted {extract_meta['mean_weighted']:.3f}) | "
                f"r(argmax, weighted)={extract_meta['r_pairs_argmax_vs_weighted']:.4f} | "
                f"r(argmax, human)={extract_meta['r_pairs_argmax_vs_human']:.4f} "
                f"(vs weighted {extract_meta['r_pairs_weighted_vs_human']:.4f})",
                flush=True,
            )
            print(f"  Rating distribution (1-9): {extract_meta['counts_1_to_9']}", flush=True)

        mask = ~np.eye(shm.N_ROCKS, dtype=bool)
        if args.mds_method in ("nonmetric", "both"):
            print(f"  Fitting 8D metric SMACOF (n_init={args.n_init}, max_iter={args.max_iter}) for initialization...", flush=True)
            t_m0 = time.perf_counter()
            metric_res = shm.fit_weighted_smacof(
                mean_sim=S,
                mask=mask,
                mode="metric",
                n_components=shm.N_DIMENSIONS,
                n_init=args.n_init,
                max_iter=args.max_iter,
                eps=args.eps,
                mds_seed=args.seed + idx,
            )
            t_m = time.perf_counter() - t_m0
            print(
                f"  Metric SMACOF done in {t_m:.1f}s | best_init={metric_res['best_init']}, "
                f"iter={metric_res['n_iter']}, stress1_metric={metric_res['stress1_metric']:.5f}",
                flush=True,
            )

            print(f"  Fitting 8D nonmetric SMACOF (primary ties, metric-initialized, max_iter={args.max_iter})...", flush=True)
            t_nm0 = time.perf_counter()
            nonmetric_res = shm.fit_weighted_smacof(
                mean_sim=S,
                mask=mask,
                mode="nonmetric",
                n_components=shm.N_DIMENSIONS,
                n_init=1,
                max_iter=args.max_iter,
                eps=args.eps,
                metric_warmup=0,
                mds_seed=args.seed + 100 + idx,
                init_X=metric_res["X"],
            )
            t_nm = time.perf_counter() - t_nm0

            rotated = shm.rotate_orthogonal_procrustes(nonmetric_res["X"], target_8d)
            run["out_mds_txt"].parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(run["out_mds_txt"], rotated, fmt="%.8f")

            r_dims = [float(np.corrcoef(rotated[:, d], ratings_arr[:, d])[0, 1]) for d in range(len(shm.TARGET_DIM_COLUMNS))]
            r_pub = float(np.corrcoef(pdist(rotated), pdist(pub_human))[0, 1])
            r_weighted_mds = float(np.corrcoef(pdist(rotated), pdist(np.loadtxt(run["weighted_mds_txt"])))[0, 1])

            print(
                f"  Nonmetric SMACOF done in {t_nm:.1f}s | iter={nonmetric_res['n_iter']} | "
                f"stress1_nonmetric={nonmetric_res['stress1_nonmetric_primary']:.5f} | "
                f"r_vs_weighted_mds={r_weighted_mds:.4f} | r_vs_pub_human={r_pub:.4f} | "
                f"mean_r6={np.mean(r_dims[:6]):.4f} | r_x'={r_dims[6]:.4f} | mean_r7={np.mean(r_dims):.4f}",
                flush=True,
            )
            print(f"  Saved rotated 8D nonmetric MDS -> {run['out_mds_txt']}", flush=True)

            coords_120 = rotated[: fsg.N_IGNEOUS]
            core = fsg.fit_core_gcm(coords_120, probs, freqs, train_idx, m_cat)
            w8 = fsg.fit_weighted_8d_gcm(coords_120, probs, freqs, train_idx, m_cat, core_fit=core, seed=args.seed)
            print(
                f"  [Nonmetric] Core GCM (P=3):       BIC={core['BIC']:.1f} | %Var={core['pct_var']:.2f}% | -lnL={core['neg_ln_L']:.1f}",
                flush=True,
            )
            print(
                f"  [Nonmetric] Weighted 8D (P=10):   BIC={w8['BIC']:.1f} | %Var={w8['pct_var']:.2f}% | -lnL={w8['neg_ln_L']:.1f}",
                flush=True,
            )

            for gcm_res in (core, w8):
                comparison_rows.append(
                    {
                        "slug": run["slug"],
                        "mds_method": "nonmetric",
                        "model": run["label"],
                        "gcm_model": gcm_res["gcm_model"],
                        "n_params": gcm_res["n_params"],
                        "BIC": gcm_res["BIC"],
                        "pct_var": gcm_res["pct_var"],
                        "neg_ln_L": gcm_res["neg_ln_L"],
                        "pearson_r": gcm_res["pearson_r"],
                        "rmse": gcm_res["rmse"],
                        "stress1_objective": nonmetric_res["stress1_nonmetric_primary"],
                        "n_iter": nonmetric_res["n_iter"],
                        "r_mds_vs_weighted": r_weighted_mds,
                        "r_mds_vs_pub_human": r_pub,
                        "mean_r6": float(np.mean(r_dims[:6])),
                        "r_x_prime": r_dims[6],
                        "mean_r7": float(np.mean(r_dims)),
                        "mds_file": run["out_mds_txt"].as_posix(),
                    }
                )

        if args.mds_method in ("ml", "both"):
            print(f"  Fitting 8D ML-MDS (n_init={args.n_init}, max_iter={args.max_iter})...", flush=True)
            cnts = mask.astype(int)
            S_clean = np.where(mask, S, 0.0)
            t_ml0 = time.perf_counter()
            ml_res = shm.fit_ml_mds(
                mean_sim=S_clean,
                cnts=cnts,
                mask=mask,
                n_components=shm.N_DIMENSIONS,
                n_init=args.n_init,
                max_iter=args.max_iter,
                mds_seed=args.seed + idx,
            )
            t_ml = time.perf_counter() - t_ml0

            rotated_ml = shm.rotate_orthogonal_procrustes(ml_res["X"], target_8d)
            run["out_ml_mds_txt"].parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(run["out_ml_mds_txt"], rotated_ml, fmt="%.8f")

            iu = np.triu_indices(shm.N_ROCKS, 1)
            s_obs = S[iu]
            d_new = pdist(rotated_ml)
            slope, intercept = np.polyfit(-d_new, s_obs, 1)
            pred_s = intercept - slope * d_new
            pct_var_sim = 100.0 * (1.0 - np.sum((s_obs - pred_s) ** 2) / np.sum((s_obs - s_obs.mean()) ** 2))
            r_dims_ml = [float(np.corrcoef(rotated_ml[:, d], ratings_arr[:, d])[0, 1]) for d in range(len(shm.TARGET_DIM_COLUMNS))]
            r_pub_ml = float(np.corrcoef(d_new, pdist(pub_human))[0, 1])
            r_weighted_ml = float(np.corrcoef(d_new, pdist(np.loadtxt(run["weighted_ml_mds_txt"])))[0, 1])

            print(
                f"  ML-MDS done in {t_ml:.1f}s | best_init={ml_res['best_init']}, iter={ml_res['n_iter']} | "
                f"stress1_ml={ml_res['stress1_objective']:.5f} | %Var(sim)={pct_var_sim:.2f}% | "
                f"r_vs_weighted_ml={r_weighted_ml:.4f} | r_vs_pub_human={r_pub_ml:.4f} | "
                f"mean_r6={np.mean(r_dims_ml[:6]):.4f} | r_x'={r_dims_ml[6]:.4f} | mean_r7={np.mean(r_dims_ml):.4f}",
                flush=True,
            )
            print(f"  Saved rotated 8D ML-MDS -> {run['out_ml_mds_txt']}", flush=True)

            coords_120_ml = rotated_ml[: fsg.N_IGNEOUS]
            core_ml = fsg.fit_core_gcm(coords_120_ml, probs, freqs, train_idx, m_cat)
            w8_ml = fsg.fit_weighted_8d_gcm(coords_120_ml, probs, freqs, train_idx, m_cat, core_fit=core_ml, seed=args.seed)
            print(
                f"  [ML-MDS] Core GCM (P=3):          BIC={core_ml['BIC']:.1f} | %Var={core_ml['pct_var']:.2f}% | -lnL={core_ml['neg_ln_L']:.1f}",
                flush=True,
            )
            print(
                f"  [ML-MDS] Weighted 8D (P=10):      BIC={w8_ml['BIC']:.1f} | %Var={w8_ml['pct_var']:.2f}% | -lnL={w8_ml['neg_ln_L']:.1f}",
                flush=True,
            )

            ml_label = run["label"].replace("argmax-int nonmetric", "argmax-int ML-MDS")
            for gcm_res in (core_ml, w8_ml):
                comparison_rows.append(
                    {
                        "slug": run["slug"],
                        "mds_method": "ml",
                        "model": ml_label,
                        "gcm_model": gcm_res["gcm_model"],
                        "n_params": gcm_res["n_params"],
                        "BIC": gcm_res["BIC"],
                        "pct_var": gcm_res["pct_var"],
                        "neg_ln_L": gcm_res["neg_ln_L"],
                        "pearson_r": gcm_res["pearson_r"],
                        "rmse": gcm_res["rmse"],
                        "stress1_objective": ml_res["stress1_objective"],
                        "n_iter": ml_res["n_iter"],
                        "r_mds_vs_weighted": r_weighted_ml,
                        "r_mds_vs_pub_human": r_pub_ml,
                        "mean_r6": float(np.mean(r_dims_ml[:6])),
                        "r_x_prime": r_dims_ml[6],
                        "mean_r7": float(np.mean(r_dims_ml)),
                        "mds_file": run["out_ml_mds_txt"].as_posix(),
                    }
                )

    # Refresh gcm_benchmarks.csv via fit_subsampled_gcm.compute_benchmarks
    print("\nUpdating output/human_mds_subsampling/gcm/gcm_benchmarks.csv ...", flush=True)
    bench_df = fsg.compute_benchmarks(probs, freqs, train_idx, m_cat, seed=args.seed)
    bench_path = fsg.DEFAULT_SUBSAMPLING_DIR / "gcm" / "gcm_benchmarks.csv"
    bench_df.to_csv(bench_path, index=False)

    comp_df = pd.DataFrame(comparison_rows)
    comp_path = fsg.DEFAULT_SUBSAMPLING_DIR / "gcm" / "vlm_argmax_int_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    print("\n=== Side-by-Side GCM Benchmark Summary (Weighted Avg vs. Argmax-Int vs. Human) ===")
    show_models = [
        "Human MDS (published 8D)",
        "GPT-4o (encourage middle)",
        "GPT-4o (encourage middle, argmax-int nonmetric)",
        "GPT-4o (encourage middle, ML-MDS)",
        "GPT-4o (baseline)",
        "GPT-4o (baseline, argmax-int nonmetric)",
        "GPT-4o (baseline, ML-MDS)",
        "Llama-4-Scout-109B/17B",
    ]
    sub_b = bench_df[bench_df["model"].isin(show_models)][
        ["model", "gcm_model", "n_params", "neg_ln_L", "BIC", "pct_var", "source"]
    ]
    print(sub_b.to_string(index=False))
    print(f"\nSaved comparison CSV -> {comp_path}")
    print(f"Updated benchmarks CSV -> {bench_path}")


if __name__ == "__main__":
    main()
