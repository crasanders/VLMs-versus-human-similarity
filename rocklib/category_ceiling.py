"""Estimate the Pearson correlation ceiling for mean rock category similarities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .pairs import category_means, human_means, participant_ratings


def estimate_category_ceiling(pairs, ratings, out=None, *, splits=1000, seed=20261218):
    """Correlate the same 465 category means across random groups of participants."""
    if splits < 2:
        raise ValueError("At least two splits are required to estimate the split standard deviation")

    def group_means(subjects):
        return category_means(human_means(pairs[subjects], ratings[subjects]))

    rng = np.random.default_rng(seed)
    n = len(pairs)
    correlations = np.empty(splits)
    for k in range(splits):
        order = rng.permutation(n)
        left = group_means(order[:n // 2])
        right = group_means(order[n // 2:])
        correlations[k] = np.corrcoef(left, right)[0, 1]

    r = correlations.mean()
    if not 0 <= r <= 1:
        raise ValueError(f"Invalid split-half reliability for the rock data: {r}")
    # Spearman–Brown estimates reliability. Pearson r has a square-root ceiling.
    reliability = 2 * r / (1 + r)
    summary = dict(participants=n, category_pairs=ratings.shape[1], splits=splits, seed=seed,
                   mean_half_r=r, sd_across_splits=correlations.std(ddof=1),
                   full_reliability=reliability, pearson_ceiling=np.sqrt(reliability))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary]).to_csv(out / "category_ceiling.csv", index=False)
        pd.DataFrame({"split": np.arange(1, splits + 1), "r": correlations}).to_csv(
            out / "category_ceiling_splits.csv", index=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save the summary and individual split correlations")
    args = parser.parse_args()
    result = estimate_category_ceiling(*participant_ratings(), args.out)
    print(f"Mean split-half r = {result['mean_half_r']:.6f}")
    print(f"Spearman–Brown reliability = {result['full_reliability']:.6f}")
    print(f"Estimated Pearson ceiling = {result['pearson_ceiling']:.6f}")
