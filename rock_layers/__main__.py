"""Reproduce the 360-rock visual layer and categorization analyses."""

import argparse
from pathlib import Path

from rocklib import pin_blas_threads

pin_blas_threads()

from rocklib.category_ceiling import estimate_category_ceiling
from rocklib.loaders import load_rock_table
from rocklib.pairs import human_means, participant_ratings
from .behavior import run_behavior
from .models import DATA
from .plots import make_figures
from .similarity import compare
from .validation import category_jackknife, layer_summary, model_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output/rock_layers"))
    parser.add_argument("--refit", action="store_true", help="Refit the three visual ML-MDS spaces")
    parser.add_argument("--cache", type=Path, help="Use a rebuilt distance directory and refit ML-MDS")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ids, _, _ = load_rock_table([])
    print("Computing item and category correlations", flush=True)
    pairs, ratings = participant_ratings()
    human = human_means(pairs, ratings)
    pools, scores, judgments = compare(ids, args.cache or DATA / "distances", human)
    scores.to_csv(out / "scores.csv", index=False)
    print("Selecting layers on 20 splits of the 360 images", flush=True)
    means = model_selection(pools, human, out)
    layer_summary(scores, means, out)
    category_jackknife(pools, human, out)
    ceiling = estimate_category_ceiling(pairs, ratings, out)["pearson_ceiling"]
    print(f"Category-level noise ceiling: {ceiling:.3f}", flush=True)
    refit = args.refit or args.cache is not None
    print("Fitting ML-MDS and GCMs" if refit else "Fitting GCMs", flush=True)
    run_behavior(pools, ids, out, refit=refit)
    print("Drawing similarity figures", flush=True)
    make_figures(scores, judgments, out / "figures", category_ceiling=ceiling)
    print(f"Results saved in {out}")


if __name__ == "__main__":
    main()
