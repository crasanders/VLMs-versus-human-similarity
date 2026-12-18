"""Compare item and category similarities for the 360 rocks."""

from pathlib import Path

import numpy as np
import pandas as pd

from rocklib.loaders import N_ROCKS, load_similarity_matrix
from rocklib.logprobs import extract_argmax_int_from_raw
from rocklib.pairs import CI, CJ, I, J, PAIR_CATEGORY, category_means
from .cache import load_cache
from .models import DATA, FAMILIES, VLMS


def ordered_pairs(frame, ids):
    """Align unordered pairs to scipy.spatial.distance.pdist order."""
    index = pd.Index(ids)
    i, j = index.get_indexer(frame.Rock1), index.get_indexer(frame.Rock2)
    key = np.minimum(i, j) * N_ROCKS + np.maximum(i, j)
    order = np.argsort(key)
    if not np.array_equal(key[order], I * N_ROCKS + J):
        raise ValueError("Missing, duplicate or unrecognized image pairs")
    return frame.iloc[order]


def vlm_ratings(ids):
    output = Path("output")
    extra = ordered_pairs(pd.read_csv(DATA / "vlm_ratings.csv.gz"), ids)
    ratings = {}
    for key, (_, _, run) in VLMS.items():
        if run:
            path = output / "vlm_360" / run / "similarities.csv"
            ratings[key] = ordered_pairs(pd.read_csv(path), ids)["Model Rating"].to_numpy(float)
        else:
            ratings[key] = extra[key].to_numpy(float)

    baseline = output / "baseline_360"
    middle = output / "encourage_middle_360"
    for label, path in [
        ("gpt4o_baseline", baseline / "chatgpt_360_similarity_matrix.csv"),
        ("gpt4o_encourage", middle / "chatgpt_encourage_middle_360_similarity_matrix.csv"),
    ]:
        matrix = load_similarity_matrix("matrix", path, ids)
        if not np.allclose(matrix, matrix.T, equal_nan=True):
            raise ValueError(f"Asymmetric matrix in {path}")
        ratings[label] = matrix[I, J]

    digits, stats = extract_argmax_int_from_raw(baseline / "raw_responses.jsonl.gz")
    pairs = ordered_pairs(pd.read_csv(baseline / "similarities.csv"), ids)
    if stats["n_records"] != len(I) or len(digits) != len(I) or not pairs["index"].is_unique:
        raise ValueError("Unexpected number of GPT-4o baseline responses")
    ratings["gpt4o_argmax"] = pairs["index"].map(digits).to_numpy(float)
    for key, values in ratings.items():
        if not np.isfinite(values).all() or values.min() < 1 or values.max() > 9:
            raise ValueError(f"Invalid ratings for {key}")
    return ratings


def vision_similarities(distances, lengths):
    """Convert Euclidean distance to the rating scale and recover cosine by the cosine rule."""
    euclidean = 9.0 - 8.0 * (distances - distances.min()) / np.ptp(distances)
    a, b = lengths[I], lengths[J]
    cosine = (a*a + b*b - distances**2) / (2*a*b)
    return euclidean, np.clip(cosine, -1, 1)


def compare(ids, directory, human):
    """Score every representation against the same human ratings."""
    observed = np.isfinite(human)
    groups = PAIR_CATEGORY[observed]
    same = CI[groups] == CJ[groups]
    human_categories = category_means(human)
    y = human[observed]
    centered = y - human_categories[groups]

    def correlations(x):
        return np.corrcoef(category_means(x), human_categories)[0, 1], np.corrcoef(x[observed], y)[0, 1]

    pools = {}
    rows = []

    def score(key, name, family, params, layer, x, cosine=None):
        pools.setdefault(key, {})[layer] = x
        category, item = correlations(x)
        residual = x[observed] - category_means(x[observed], groups)[groups]
        row = dict(model_id=key, model=name, family=family, total_params=params, layer=layer,
                   block=int(layer[1:]) if layer != "final" else np.nan,
                   category_r=category, item_r=item, n_pairs=len(y), n_same_subtype=same.sum(),
                   r_after_subtype_pair_centering=np.corrcoef(residual, centered)[0, 1],
                   r_within_subtype_centered=np.corrcoef(residual[same], centered[same])[0, 1])
        if cosine is not None:
            row["cosine_category_r"], row["cosine_item_r"] = correlations(cosine)
            unit = -np.sqrt(2 * (1 - cosine))
            row["unit_euclidean_category_r"], row["unit_euclidean_item_r"] = correlations(unit)
        rows.append(row)

    for key, layer, distances, lengths in load_cache(directory, ids):
        x, cosine = vision_similarities(distances, lengths)
        score(key, *FAMILIES[key], layer, x, cosine)

    ratings = vlm_ratings(ids)
    labels = {key: (name, params) for key, (name, params, _) in VLMS.items()}
    labels.update(gpt4o_baseline=("GPT-4o (baseline)", None),
                  gpt4o_encourage=("GPT-4o (encourage middle)", None),
                  gpt4o_argmax=("GPT-4o (integers only)", None))
    for key, (name, params) in labels.items():
        score(key, name, "VLMs", params, "final", ratings[key])
    return pools, pd.DataFrame(rows), pd.DataFrame(dict(human_retained253=human, **ratings))
