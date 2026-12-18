"""Check numerical results against the reference runs on the 360 rocks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE = Path(__file__).with_name("reference")


def compare(out, name, keys, tolerance):
    expected = pd.read_csv(REFERENCE / f"{name}.csv").set_index(keys)
    actual = pd.read_csv(out / f"{name}.csv").set_index(keys)[expected.columns]
    pd.testing.assert_frame_equal(actual.sort_index(), expected.sort_index(), check_dtype=False,
                                  check_exact=False, rtol=0, atol=tolerance, obj=name)
    print(f"{name}: {len(actual)} rows matched")


def check(out):
    compare(out, "scores", ["model_id", "layer"], 1e-7)
    compare(out, "image_disjoint_summary", ["comparison", "metric"], 1e-7)
    compare(out, "axes", ["model"], 1e-4)
    compare(out, "fits", ["model", "gcm_model"], 1e-3)
    compare(out, "heldout_core", ["model", "subset"], 1e-3)

    ceiling = pd.read_csv(out / "category_ceiling.csv").iloc[0]
    half_r = pd.read_csv(out / "category_ceiling_splits.csv").r
    np.testing.assert_equal([ceiling.participants, ceiling.category_pairs, ceiling.splits, ceiling.seed],
                            [253, 465, 1000, 20261218])
    np.testing.assert_equal(len(half_r), ceiling.splits)
    np.testing.assert_allclose([half_r.mean(), half_r.std()], [ceiling.mean_half_r, ceiling.sd_across_splits])
    np.testing.assert_allclose([ceiling.mean_half_r, ceiling.full_reliability, ceiling.pearson_ceiling],
                               [.952912084, .975888358, .987870618], rtol=0, atol=1e-8)
    print("Category-level split-half reliability and noise ceiling matched")

    splits = pd.read_csv(out / "image_disjoint_splits.csv").sort_values(["split", "half"])
    indices = np.array([list(map(int, row.split())) for row in splits.image_indices_zero_based])
    np.testing.assert_array_equal(np.sort(indices.reshape(20, 360)), np.tile(np.arange(360), (20, 1)))
    np.testing.assert_array_equal([np.bincount(row // 12) for row in indices], np.full((40, 30), 6))

    predictions = pd.read_csv(out / "heldout_predictions.csv")
    counts = predictions.groupby(["model", "fold"]).studied.agg(["size", "sum"])
    np.testing.assert_array_equal(counts, np.tile([24, 6], (25, 1)))
    np.testing.assert_array_equal(predictions.groupby("model").rock.nunique(), [120] * 5)
    print("Image splits, joint classifier selection and response folds matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output/rock_layers"))
    check(parser.parse_args().out)
