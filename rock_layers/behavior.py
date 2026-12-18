"""Compare 8D rock spaces with human perceptual axes and classification responses."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform

import fit_gcm as gcm
from fit_mds import TARGET_DIM_COLUMNS, fit_ml_mds, rotate_orthogonal_procrustes
from rocklib.loaders import (
    N_CATEGORIES, N_IGNEOUS, N_ROCKS, N_TOKENS, load_igneous_rock_ids,
    load_mds_coords, load_rock_table,
)

from .models import DATA, MDS_SPACES

MDS_DIR = DATA / "mds"
HUMAN = "Human MDS (ML-MDS)"
GPT = "GPT-4o (encourage middle)"


def _load_space(path, ids):
    if path.suffix == ".csv" and pd.read_csv(path, usecols=["Rock"])["Rock"].tolist() != ids:
        raise ValueError(f"Unexpected rock order in {path}")
    coords = load_mds_coords(path)
    if coords.shape != (N_ROCKS, gcm.N_DIMENSIONS) or not np.isfinite(coords).all():
        raise ValueError(f"Invalid MDS coordinates in {path}")
    return coords


def _fit_space(values, target):
    """Select the lowest residual sum of squares across ten independent starts."""
    if values.shape != (N_ROCKS * (N_ROCKS - 1) // 2,) or not np.isfinite(values).all():
        raise ValueError("Expected one similarity for each pair of distinct rocks")
    similarities = squareform(values)
    mask = ~np.eye(N_ROCKS, dtype=bool)
    runs, solutions = [], []
    for seed in range(4400, 4410):
        fit = fit_ml_mds(similarities, mask.astype(int), mask, n_init=1, mds_seed=seed)
        offsets = values + pdist(fit["X"])
        intercept = offsets.mean()
        runs.append(dict(seed=seed, iterations=fit["n_iter"], intercept=intercept,
                         sse=np.sum((offsets - intercept) ** 2), stress=fit["stress1_objective"]))
        solutions.append(fit["X"])
    best = np.argmin([run["sse"] for run in runs])
    return rotate_orthogonal_procrustes(solutions[best], target), runs


def _response_folds(studied):
    """Balance five folds by category and study status, holding out 24 rocks each."""
    rng = np.random.default_rng(1729)
    folds = np.full(N_IGNEOUS, -1)
    for category in range(N_CATEGORIES):
        group = np.arange(N_IGNEOUS) // N_TOKENS == category
        ix = np.r_[rng.permutation(np.flatnonzero(group & studied)),
                   rng.permutation(np.flatnonzero(group & ~studied))]
        folds[ix] = (np.arange(len(ix)) + category) % 5
    if not np.all(np.bincount(folds) == 24) or not np.all(np.bincount(folds[studied]) == 6):
        raise ValueError("Expected 6 studied and 18 new rocks per fold")
    return folds


def _predict_heldout(coords, probs, counts, training, categories, folds):
    # Only classification responses are withheld. Each fit retains the same 30 exemplars.
    distances = cdist(coords, coords[training])
    predictions = np.empty_like(probs)
    for fold in range(5):
        test = folds == fold
        train_counts = counts.copy()
        train_counts[test] = 0
        fit = gcm.fit_core_gcm(coords, probs, train_counts, training, categories)
        scaled = fit["c"] / np.sqrt(gcm.N_DIMENSIONS) * distances[test]
        predictions[test] = gcm.gcm_probabilities(scaled, categories, fit["gamma"], fit["eps"])
    if not np.allclose(predictions.sum(axis=1), 1.0):
        raise ValueError("Invalid held-out response probabilities")
    return predictions


def run_behavior(pools, ids, out, refit=False):
    """Fit core and attention-weighted GCMs and predict held-out responses.

    By default use saved ML-MDS solutions. With refit=True, estimate the three
    visual spaces from their condensed similarity vectors before fitting GCMs.
    """
    ids = list(ids)
    canonical, _, target = load_rock_table(TARGET_DIM_COLUMNS)
    if ids != canonical or ids[:N_IGNEOUS] != load_igneous_rock_ids():
        raise ValueError("Expected canonical image order with igneous rocks first")
    out.mkdir(parents=True, exist_ok=True)
    spaces = {HUMAN: _load_space(gcm.HUMAN_100_ML_MDS_PATH, ids),
              GPT: _load_space(gcm.GPT4O_ENCOURAGE_ML_MDS_PATH, ids)}
    starts = []
    for label, (model, layer) in MDS_SPACES.items():
        filename = label.replace(":", "_") + ".csv"
        if refit:
            coords, runs = _fit_space(pools[model][layer], target)
            starts.extend(dict(model=label, **run) for run in runs)
            (out / "mds").mkdir(exist_ok=True)
            columns = [f"Dim {d + 1}" for d in range(gcm.N_DIMENSIONS)]
            pd.DataFrame(coords, index=ids, columns=columns).to_csv(out / "mds" / filename, index_label="Rock")
            spaces[label] = coords
        else:
            spaces[label] = _load_space(MDS_DIR / filename, ids)
    if refit:
        pd.DataFrame(starts).to_csv(out / "mds_starts.csv", index=False)

    probs, counts, training, categories = gcm.load_categorization_data()
    studied = np.isin(np.arange(N_IGNEOUS), training)
    folds = _response_folds(studied)
    axes, fits, heldout, predictions, summary = [], [], [], [], []
    for label, coords in spaces.items():
        # Compare axes in the human MDS orientation. Fit attention weights in
        # the orientation defined by the seven normative attribute ratings.
        aligned = coords if label == HUMAN else rotate_orthogonal_procrustes(coords, spaces[HUMAN])
        rs = [np.corrcoef(a, b)[0, 1] for a, b in zip(aligned.T, spaces[HUMAN].T)]
        axes.append(dict(model=label, mean=np.mean(rs), **{f"D{i+1}": r for i, r in enumerate(rs)}))
        x = coords[:N_IGNEOUS]
        core = gcm.fit_core_gcm(x, probs, counts, training, categories)
        weighted = gcm.fit_weighted_8d_gcm(x, probs, counts, training, categories, core, seed=42)
        fits.extend(dict(model=label, **fit) for fit in (core, weighted))

        pred = _predict_heldout(x, probs, counts, training, categories, folds)
        for i, row in enumerate(pred):
            predictions.append(dict(model=label, rock=ids[i], fold=folds[i], studied=studied[i],
                                    **{f"p{j+1}": p for j, p in enumerate(row)}))
        for subset, ix in (("all", slice(None)), ("studied", studied), ("transfer", ~studied)):
            metrics = gcm.compute_gcm_metrics(pred[ix], probs[ix], counts[ix], core["n_params"])
            trials = counts[ix].sum()
            heldout.append(dict(model=label, subset=subset, items=len(pred[ix]), trials=trials,
                                nll_per_trial=metrics["neg_ln_L"] / trials, pct_var=metrics["pct_var"]))
            if subset == "all":
                summary.append(dict(representation=label, mean_axis_r=np.mean(rs),
                                    core_pct_var=core["pct_var"], weighted_pct_var=weighted["pct_var"],
                                    heldout_core_pct_var=metrics["pct_var"],
                                    heldout_nll_per_trial=metrics["neg_ln_L"] / trials))

    for name, rows in (("axes", axes), ("fits", fits), ("heldout_core", heldout),
                       ("heldout_predictions", predictions), ("behavior_summary", summary)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
