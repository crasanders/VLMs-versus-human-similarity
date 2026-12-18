"""Image and category pairs in the 360-rock similarity study."""

import numpy as np

from .loaders import EXPECTED_SUBJECTS, N_ROCKS, N_SUBTYPES, N_TOKENS, load_human_trials

# Image pairs follow scipy.spatial.distance.pdist order. Category pairs include the diagonal.
I, J = np.triu_indices(N_ROCKS, 1)
CI, CJ = np.triu_indices(N_SUBTYPES)
CATEGORY = np.full((N_SUBTYPES, N_SUBTYPES), -1)
CATEGORY[CI, CJ] = np.arange(len(CI))
PAIR_CATEGORY = CATEGORY[I // N_TOKENS, J // N_TOKENS]


def participant_ratings():
    """Return image-pair indices and ratings, one row per participant."""
    trials = load_human_trials()
    i, j = trials[:, :2].astype(int).T
    index = np.full((N_ROCKS, N_ROCKS), -1)
    index[I, J] = np.arange(len(I))
    pairs = index[i, j].reshape(EXPECTED_SUBJECTS, -1)
    if np.unique(pairs).size != 53798 or not np.all(
        np.sort(PAIR_CATEGORY[pairs], axis=1) == np.arange(len(CI))
    ):
        raise ValueError("Expected 53,798 image pairs and one rating per category pair per participant")
    return pairs, trials[:, 2].reshape(pairs.shape)


def human_means(pairs, ratings):
    """Average repeated ratings of each image pair. Unobserved pairs are missing."""
    counts = np.bincount(pairs.ravel(), minlength=len(I))
    totals = np.bincount(pairs.ravel(), weights=ratings.ravel(), minlength=len(I))
    return np.divide(totals, counts, out=np.full(len(I), np.nan), where=counts > 0)


def category_means(values, groups=PAIR_CATEGORY):
    """Give each distinct observed image pair equal weight within a category pair."""
    valid = np.isfinite(values)
    counts = np.bincount(groups[valid], minlength=len(CI))
    if np.any(counts == 0):
        raise ValueError("An entire category pair is missing")
    return np.bincount(groups[valid], weights=values[valid]) / counts
