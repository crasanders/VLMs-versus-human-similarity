"""Collect logprob-weighted direct dimension ratings from GPT-4o (gpt-4o-2024-08-06)
across all 360 rocks on the 7 normative dimensions (6 from dimension_ratings.ipynb +
Red/Green Hue for x'), then orthogonally rotate all 8 full-data GPT-4o 8D MDS
solutions onto GPT-4o's own 7 dimension ratings and compare dimension alignment and
Weighted 8D GCM fits against human-7-rotated versions.

Usage:
    python collect_gpt4o_dimension_ratings.py [--workers 12] [--model gpt-4o-2024-08-06]
    python collect_gpt4o_dimension_ratings.py --rotate-only
"""

from __future__ import annotations

from rocklib import pin_blas_threads

pin_blas_threads()

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import openai
import pandas as pd
from scipy.spatial.distance import pdist
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

import fit_gcm
import fit_mds
from rocklib.loaders import N_IGNEOUS, ROCKS_TABLE_PATH, load_mds_coords, load_rock_table
from rocklib.logprobs import load_number_map, ratings_from_top_logprobs

IMAGE_FOLDER = Path("data/360 Rocks")
DEFAULT_OUTPUT_DIR = Path("output/gpt4o_dimension_ratings")

# 7 normative dimensions in canonical TARGET_DIM_COLUMNS order:
# (dim_name, human_col, adjective, low_value, high_value, low_ex, high_ex, long_description)
DIMENSIONS = [
    (
        "Lightness of Color",
        "Lightness",
        "light or dark",
        "very dark",
        "very light",
        "S_Bituminous Coal_09",
        "M_Marble_04",
        "is made up of mostly dark colors like black or mostly light colors like white",
    ),
    (
        "Grain Size",
        "Grain Size",
        "fine-grained or coarse-grained",
        "very fine-grained",
        "very coarse-grained",
        "I_Obsidian_09",
        "S_Breccia_11",
        "is made up of fine, possibly imperceptible particles or is made up of coarse chunks",
    ),
    (
        "Roughness",
        "Roughness",
        "smooth or rough",
        "very smooth",
        "very rough",
        "S_Chert_03",
        "I_Pumice_06",
        "has a smooth, flat texture or has a rough, bumpy texture",
    ),
    (
        "Shininess",
        "Shininess",
        "dull or shiny",
        "very dull",
        "very shiny",
        "I_Rhyolite_11",
        "M_Anthracite_12",
        "is dull and matte or shiny and sparkly",
    ),
    (
        "Organization",
        "Organization",
        "unstructured or organized",
        "composed of unstructured fragments",
        "composed of organized stripes, layers, or grains",
        "S_Conglomerate_03",
        "M_Gneiss_07",
        "is composed of disorganized fragments put together haphazardly, or is made up of stripes, layers, or grains organized in a regular fashion",
    ),
    (
        "Saturation",
        "Munsell Chroma",
        "desaturated or saturated",
        "very desaturated and uncolorful",
        "very saturated and vibrant",
        "I_Andesite_06",
        "S_Sandstone_12",
        "is gray and lacking color or is vibrant and colorful",
    ),
    (
        "Red/Green Hue",
        "x'",
        "greenish or reddish",
        "very green or blue-green",
        "very red or reddish-pink",
        "M_Slate_01",
        "S_Dolomite_02",
        "has a green or blue-green hue (1), a neutral/gray/achromatic hue (5), or a red or reddish-pink hue (9)",
    ),
]

# All 8 full-data GPT-4o 8D MDS solutions
GPT4O_MDS_SOLUTIONS = [
    ("GPT-4o encourage (weighted, nonmetric)", Path("data/MDS Solutions/nonmetric_encourage_8d_rotated.txt")),
    ("GPT-4o baseline (weighted, nonmetric)", Path("data/MDS Solutions/nonmetric_baseline_8d_rotated.txt")),
    ("GPT-4o encourage (weighted, ML-MDS)", Path("data/MDS Solutions/ml_encourage_8d_rotated.txt")),
    ("GPT-4o baseline (weighted, ML-MDS)", Path("data/MDS Solutions/ml_baseline_8d_rotated.txt")),
    ("GPT-4o encourage (argmax-int, nonmetric)", Path("data/MDS Solutions/nonmetric_argmax_int_encourage_8d_rotated.txt")),
    ("GPT-4o baseline (argmax-int, nonmetric)", Path("data/MDS Solutions/nonmetric_argmax_int_baseline_8d_rotated.txt")),
    ("GPT-4o encourage (argmax-int, ML-MDS)", Path("data/MDS Solutions/ml_argmax_int_encourage_8d_rotated.txt")),
    ("GPT-4o baseline (argmax-int, ML-MDS)", Path("data/MDS Solutions/ml_argmax_int_baseline_8d_rotated.txt")),
]

HUMAN_ML_MDS_PATH = Path("output/human_mds_subsampling/ml/mds_solutions/mds_pct100_rep00.csv")
HUMAN_NONMETRIC_MDS_PATH = Path("output/human_mds_subsampling/nonmetric/mds_solutions/mds_pct100_rep00.csv")

def load_image_b64_cache(rock_ids: list[str]) -> dict[str, str]:
    """Pre-encode all 360 rock JPEGs into base64 strings once."""
    cache: dict[str, str] = {}
    for rid in rock_ids:
        p = IMAGE_FOLDER / f"{rid}.jpg"
        if not p.exists():
            raise FileNotFoundError(f"Missing rock image: {p}")
        cache[rid] = base64.b64encode(p.read_bytes()).decode("utf-8")
    return cache


def create_messages(dim_spec: tuple, rock_id: str, img_cache: dict[str, str]) -> list[dict]:
    dim_name, _human_col, adjective, low_value, high_value, low_ex, high_ex, long_desc = dim_spec
    system_prompt = (
        "You are a participant in a study in which you are shown images of rocks and "
        f"must rate them on their {dim_name.lower()}, which refers to whether the rock "
        f"{long_desc}. Make your ratings on a 1-9 scale, with 1 being {low_value} "
        f"and 9 being {high_value}. Try to use the full range of the scale. "
        "Only respond with a single number from 1 to 9. Do not explain your reasoning."
    )
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"This is an example of a rock that is {low_value}."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_cache[low_ex]}"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"This is an example of a rock that is {high_value}."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_cache[high_ex]}"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"How {adjective} is this rock?"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_cache[rock_id]}"}},
            ],
        },
    ]


def _log_retry(retry_state) -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    print(f"  [retry #{retry_state.attempt_number}] {type(exc).__name__}: {exc}", flush=True)


def _is_retryable_openai_error(exc: BaseException) -> bool:
    if isinstance(exc, openai.RateLimitError):
        msg = str(exc).lower()
        if "insufficient_quota" in msg or "credit_balance_exhausted" in msg:
            return False
        return True
    return isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError))


@retry(
    wait=wait_random_exponential(min=1, max=30),
    stop=stop_after_attempt(8),
    retry=retry_if_exception(_is_retryable_openai_error),
    before_sleep=_log_retry,
)
def call_openai(client: openai.OpenAI, model: str, messages: list[dict], seed: int):
    return client.chat.completions.create(
        model=model,
        messages=messages,
        logprobs=True,
        top_logprobs=20,
        seed=seed,
        max_completion_tokens=1,
    )


def load_existing_records(raw_jsonl: Path, raw_jsonl_gz: Path) -> dict[tuple[str, str], dict]:
    """Load already-collected (Rock, Dimension) records for resumable collection."""
    records: dict[tuple[str, str], dict] = {}
    if raw_jsonl_gz.exists():
        with gzip.open(raw_jsonl_gz, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    records[(rec["rock"], rec["dimension"])] = rec
    if raw_jsonl.exists():
        with raw_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    records[(rec["rock"], rec["dimension"])] = rec
    return records


def collect_ratings(
    rock_ids: list[str],
    human_table: pd.DataFrame,
    output_dir: Path,
    model: str,
    seed: int,
    workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect (or resume) all 7 x 360 direct dimension ratings from GPT-4o."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = output_dir / "raw_responses.jsonl"
    raw_jsonl_gz = output_dir / "raw_responses.jsonl.gz"

    number_map = load_number_map()
    existing = load_existing_records(raw_jsonl, raw_jsonl_gz)

    tasks = [
        (dim_spec, rid)
        for dim_spec in DIMENSIONS
        for rid in rock_ids
        if (rid, dim_spec[0]) not in existing
    ]
    total_expected = len(DIMENSIONS) * len(rock_ids)
    print(
        f"GPT-4o direct dimension ratings: {len(existing)}/{total_expected} cached, {len(tasks)} to query "
        f"(model={model}, workers={workers})",
        flush=True,
    )

    if tasks:
        img_cache = load_image_b64_cache(rock_ids)
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key and Path("openai_key.txt").exists():
            api_key = Path("openai_key.txt").read_text(encoding="utf-8").strip()
        client = openai.OpenAI(api_key=api_key or None, timeout=30.0, max_retries=0)
        write_lock = threading.Lock()
        done_count = 0
        t0 = time.perf_counter()

        def worker_fn(dim_spec: tuple, rid: str) -> dict:
            messages = create_messages(dim_spec, rid, img_cache)
            resp = call_openai(client, model=model, messages=messages, seed=seed)
            top_lps = [
                {"token": lp.token, "logprob": float(lp.logprob)}
                for lp in resp.choices[0].logprobs.content[0].top_logprobs
            ]
            w_avg, argmax_int = ratings_from_top_logprobs(top_lps, number_map)
            return {
                "rock": rid,
                "dimension": dim_spec[0],
                "human_col": dim_spec[1],
                "weighted_rating": w_avg,
                "argmax_int_rating": argmax_int,
                "sampled_content": resp.choices[0].message.content,
                "model": resp.model,
                "top_logprobs": top_lps,
            }

        with raw_jsonl.open("a", encoding="utf-8") as out_fh:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(worker_fn, d, r): (d[0], r) for d, r in tasks}
                for fut in as_completed(futs):
                    rec = fut.result()
                    with write_lock:
                        out_fh.write(json.dumps(rec) + "\n")
                        out_fh.flush()
                        existing[(rec["rock"], rec["dimension"])] = rec
                        done_count += 1
                        if done_count % 50 == 0 or done_count == len(tasks):
                            elapsed = time.perf_counter() - t0
                            rate = done_count / max(elapsed, 1e-6)
                            rem = (len(tasks) - done_count) / max(rate, 1e-6)
                            print(
                                f"  Progress: {len(existing)}/{total_expected} "
                                f"({done_count}/{len(tasks)} new, {rate:.1f} req/s, ~{rem:.0f}s left)",
                                flush=True,
                            )

        # Compress complete raw_responses to .jsonl.gz and remove uncompressed file
        with gzip.open(raw_jsonl_gz, "wt", encoding="utf-8") as gz_fh:
            for dim_spec in DIMENSIONS:
                for rid in rock_ids:
                    gz_fh.write(json.dumps(existing[(rid, dim_spec[0])]) + "\n")
        if raw_jsonl.exists():
            raw_jsonl.unlink()

    if len(existing) != total_expected:
        raise RuntimeError(f"Expected {total_expected} ratings, found {len(existing)}")

    # Build long and wide DataFrames aligned to canonical rock_ids
    human_by_rock = human_table.copy()
    human_by_rock["Rock"] = rock_ids
    human_by_rock = human_by_rock.set_index("Rock")

    long_rows = []
    wide_data: dict[str, list[float]] = {d[0]: [] for d in DIMENSIONS}
    for dim_spec in DIMENSIONS:
        dim_name, human_col = dim_spec[0], dim_spec[1]
        for rid in rock_ids:
            rec = existing[(rid, dim_name)]
            h_val = float(human_by_rock.loc[rid, human_col])
            long_rows.append(
                {
                    "Rock": rid,
                    "Dimension": dim_name,
                    "Human Column": human_col,
                    "Human Rating": h_val,
                    "GPT4o Weighted Rating": float(rec["weighted_rating"]),
                    "GPT4o Argmax Int Rating": int(rec["argmax_int_rating"]),
                }
            )
            wide_data[dim_name].append(float(rec["weighted_rating"]))

    long_df = pd.DataFrame(long_rows)
    wide_df = pd.DataFrame(wide_data, index=rock_ids)
    wide_df.index.name = "Rock"

    long_df.to_csv(output_dir / "dimension_ratings_long.csv", index=False)
    wide_df.to_csv(output_dir / "dimension_ratings_wide.csv", index=True)
    return long_df, wide_df


def rotate_and_evaluate(
    wide_df: pd.DataFrame,
    human_ratings_arr: np.ndarray,
    output_dir: Path,
    seed: int,
) -> pd.DataFrame:
    """Rotate all 8 GPT-4o 8D MDS solutions onto GPT-4o's own 7 dimension ratings & compare GCM fits."""
    gpt_arr = wide_df[[d[0] for d in DIMENSIONS]].to_numpy(dtype=float)
    if np.isnan(gpt_arr).any():
        raise ValueError("Found NaNs in GPT-4o wide dimension ratings")

    # Direct rating correlation between GPT-4o and Human across all 360 rocks
    print("\n=== Direct Dimension Ratings: GPT-4o vs. Human (360 Rocks) ===")
    for idx, dim_spec in enumerate(DIMENSIONS):
        r_direct = float(np.corrcoef(gpt_arr[:, idx], human_ratings_arr[:, idx])[0, 1])
        print(
            f"  Dim {idx + 1} | {dim_spec[0]:20s} vs {dim_spec[1]:15s} | "
            f"r = {r_direct:+.4f} | GPT-4o mean={gpt_arr[:, idx].mean():.2f} (sd={gpt_arr[:, idx].std(ddof=1):.2f})"
        )

    # Z-score GPT-4o's 7 direct ratings and pad with 1 zero column for Dim 8
    gpt_z = (gpt_arr - gpt_arr.mean(axis=0)) / gpt_arr.std(axis=0, ddof=0)
    gpt_target_8d = np.pad(gpt_z, ((0, 0), (0, fit_mds.N_DIMENSIONS - gpt_z.shape[1])))

    probs, freqs, train_idx, m_cat = fit_gcm.load_categorization_data()
    rows = []

    print("\n=== Rotating 8 GPT-4o MDS Solutions onto GPT-4o's Own 7 Ratings & Fitting GCMs ===")
    for label, src_path in GPT4O_MDS_SOLUTIONS:
        if not src_path.exists():
            print(f"  Skipping missing {src_path}")
            continue
        X_hum7 = np.loadtxt(src_path)
        X_gpt7 = fit_mds.rotate_orthogonal_procrustes(X_hum7, gpt_target_8d)

        # Save newly rotated MDS solution alongside existing ones
        out_path = src_path.with_name(src_path.stem + "_onto_gpt4o7.txt")
        np.savetxt(out_path, X_gpt7, fmt="%.8f")

        # Verify distance preservation
        if not np.allclose(pdist(X_hum7), pdist(X_gpt7), rtol=1e-6, atol=1e-8):
            raise AssertionError(f"Distance mismatch after rotation for {src_path}")

        # Dimension correlations for both rotations
        r_hum7_vs_hum = [float(np.corrcoef(X_hum7[:, d], human_ratings_arr[:, d])[0, 1]) for d in range(7)]
        r_hum7_vs_gpt = [float(np.corrcoef(X_hum7[:, d], gpt_arr[:, d])[0, 1]) for d in range(7)]
        r_gpt7_vs_gpt = [float(np.corrcoef(X_gpt7[:, d], gpt_arr[:, d])[0, 1]) for d in range(7)]
        r_gpt7_vs_hum = [float(np.corrcoef(X_gpt7[:, d], human_ratings_arr[:, d])[0, 1]) for d in range(7)]

        # GCM fits (Core + Weighted 8D) on both rotations
        core_hum = fit_gcm.fit_core_gcm(X_hum7[:N_IGNEOUS], probs, freqs, train_idx, m_cat)
        w8_hum = fit_gcm.fit_weighted_8d_gcm(X_hum7[:N_IGNEOUS], probs, freqs, train_idx, m_cat, core_fit=core_hum, seed=seed)

        core_gpt = fit_gcm.fit_core_gcm(X_gpt7[:N_IGNEOUS], probs, freqs, train_idx, m_cat)
        w8_gpt = fit_gcm.fit_weighted_8d_gcm(X_gpt7[:N_IGNEOUS], probs, freqs, train_idx, m_cat, core_fit=core_gpt, seed=seed)

        print(
            f"  {label:40s} | "
            f"mean_r7(vs own): {np.mean(r_gpt7_vs_gpt):.4f} (vs hum: {np.mean(r_gpt7_vs_hum):.4f} vs hum-rot {np.mean(r_hum7_vs_hum):.4f}) | "
            f"W8D BIC: gpt4o7={w8_gpt['BIC']:.1f} ({w8_gpt['pct_var']:.2f}%) vs hum7={w8_hum['BIC']:.1f} ({w8_hum['pct_var']:.2f}%) "
            f"[delta={w8_gpt['BIC'] - w8_hum['BIC']:+.1f}]",
            flush=True,
        )

        for rot_name, core_r, w8_r, r_vs_own, r_vs_h, fpath in [
            ("human_7dims", core_hum, w8_hum, r_hum7_vs_gpt, r_hum7_vs_hum, src_path),
            ("gpt4o_7dims", core_gpt, w8_gpt, r_gpt7_vs_gpt, r_gpt7_vs_hum, out_path),
        ]:
            rows.append(
                {
                    "model": label,
                    "rotation_target": rot_name,
                    "core_BIC": core_r["BIC"],
                    "core_pct_var": core_r["pct_var"],
                    "core_neg_ln_L": core_r["neg_ln_L"],
                    "w8_BIC": w8_r["BIC"],
                    "w8_pct_var": w8_r["pct_var"],
                    "w8_neg_ln_L": w8_r["neg_ln_L"],
                    "mean_r6_vs_gpt4o_ratings": float(np.mean(r_vs_own[:6])),
                    "r_xprime_vs_gpt4o_ratings": r_vs_own[6],
                    "mean_r7_vs_gpt4o_ratings": float(np.mean(r_vs_own)),
                    "mean_r6_vs_human_ratings": float(np.mean(r_vs_h[:6])),
                    "r_xprime_vs_human_ratings": r_vs_h[6],
                    "mean_r7_vs_human_ratings": float(np.mean(r_vs_h)),
                    **{f"w{d + 1}": w8_r[f"w{d + 1}"] for d in range(fit_mds.N_DIMENSIONS)},
                    "mds_file": fpath.as_posix(),
                }
            )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(output_dir / "mds_rotation_gcm_comparison.csv", index=False)
    print(f"\nSaved comparison CSV -> {output_dir / 'mds_rotation_gcm_comparison.csv'}")

    # Direct column-wise correlations of self-rotated GPT-4o MDS against matching Human 8D MDS
    # (zero human calibration; |r| reported for unrated orthogonal residual D8)
    human_targets = {
        "ML-MDS": HUMAN_ML_MDS_PATH,
        "nonmetric": HUMAN_NONMETRIC_MDS_PATH,
    }
    mds_corr_rows = []
    print("\n=== Self-Rotated GPT-4o MDS vs. Human 8D MDS (Zero Human Calibration; |r| for D8) ===")
    for label, src_path in GPT4O_MDS_SOLUTIONS:
        out_path = src_path.with_name(src_path.stem + "_onto_gpt4o7.txt")
        if not out_path.exists():
            continue
        mds_type = "ML-MDS" if "ML-MDS" in label else "nonmetric"
        target_path = human_targets[mds_type]
        if not target_path.exists():
            continue
        X_gpt7 = load_mds_coords(out_path)
        H = load_mds_coords(target_path)
        rs_signed = [float(np.corrcoef(X_gpt7[:, d], H[:, d])[0, 1]) for d in range(fit_mds.N_DIMENSIONS)]
        rs_display = rs_signed[:7] + [abs(rs_signed[7])]
        mean_8 = float(np.mean(rs_display))
        mean_7 = float(np.mean(rs_signed[:7]))
        print(
            f"  {label:40s} | "
            + " ".join(f"{r:.3f}" for r in rs_display)
            + f" | Mean8={mean_8:.3f} (Mean7={mean_7:.3f}, signed D8={rs_signed[7]:+.3f})"
        )
        mds_corr_rows.append(
            {
                "model": label,
                "mds_method": mds_type,
                **{f"D{d + 1}": rs_display[d] for d in range(fit_mds.N_DIMENSIONS)},
                "D8_signed": rs_signed[7],
                "mean_8d": mean_8,
                "mean_7d": mean_7,
                "mds_file": out_path.as_posix(),
                "human_target": target_path.as_posix(),
            }
        )
    if mds_corr_rows:
        corr_df = pd.DataFrame(mds_corr_rows)
        corr_path = output_dir / "self_rotated_vs_human_mds.csv"
        corr_df.to_csv(corr_path, index=False)
        print(f"Saved self-rotated MDS correlation CSV -> {corr_path}")

    return comp_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=str, default="gpt-4o-2024-08-06")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--gcm-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rotate-only", action="store_true", help="Skip API collection and rotate from saved wide CSV")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    human_table = pd.read_csv(ROCKS_TABLE_PATH, index_col=0)
    rock_ids, ratings_df, _ = load_rock_table(fit_mds.TARGET_DIM_COLUMNS, fit_mds.N_DIMENSIONS, ROCKS_TABLE_PATH)
    human_ratings_arr = ratings_df.to_numpy(dtype=float)

    if args.rotate_only:
        wide_df = pd.read_csv(args.output_dir / "dimension_ratings_wide.csv", index_col="Rock")
    else:
        _, wide_df = collect_ratings(
            rock_ids=rock_ids,
            human_table=human_table,
            output_dir=args.output_dir,
            model=args.model,
            seed=args.seed,
            workers=args.workers,
        )

    rotate_and_evaluate(wide_df, human_ratings_arr, args.output_dir, seed=args.gcm_seed)


if __name__ == "__main__":
    main()
