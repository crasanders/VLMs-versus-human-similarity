"""Select layers on disjoint image sets and measure sensitivity to rock categories."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import t

from rocklib.loaders import N_ROCKS, N_SUBTYPES, N_TOKENS
from rocklib.pairs import CI, CJ, I, J, PAIR_CATEGORY, category_means
from .models import BLOCKS, MDS_SPACES


def image_splits():
    rng = np.random.default_rng(87413)
    for _ in range(20):
        first = np.zeros(N_ROCKS, dtype=bool)
        for c in range(N_SUBTYPES):
            first[c * N_TOKENS + rng.permutation(N_TOKENS)[:N_TOKENS // 2]] = True
        yield first, ~first


def column_correlations(x, y):
    x = x - x.mean(axis=0)
    y = y - y.mean()
    return (x.T @ y) / (np.linalg.norm(x, axis=0) * np.linalg.norm(y))


def half_scores(mask, human, vectors):
    """Correlate each candidate with the same human observations in a half."""
    index = np.flatnonzero(mask[I] & mask[J])
    groups = PAIR_CATEGORY[index]
    y = human[index]
    observed = np.isfinite(y)
    x = vectors[:, index].T
    # Each column assigns one image pair to its category mean with weight 1/n.
    weights = 1 / np.bincount(groups)[groups]
    average = csr_matrix((weights, (groups, np.arange(len(groups)))))
    return {
        "category": column_correlations(average @ x, category_means(y, groups)),
        "item": column_correlations(x[observed], y[observed]),
    }


def model_selection(pools, human, out):
    splits = list(image_splits())
    images = [dict(split=rep, half=side, image_indices_zero_based=" ".join(map(str, np.flatnonzero(mask))))
              for rep, halves in enumerate(splits) for side, mask in enumerate(halves)]
    pd.DataFrame(images).to_csv(out / "image_disjoint_splits.csv", index=False)

    # For each model and test half, keep the training winner and the final output.
    rows = []
    families = {"tv": "vision_classifier", "clip": "clip", "dino": "dinov3"}
    for model, candidates in sorted(pools.items()):
        family = families.get(model.split("_")[0], "vlm")
        labels = list(candidates)
        last = labels.index("final")
        vectors = np.stack(list(candidates.values()))
        for rep, halves in enumerate(splits):
            scores = [half_scores(mask, human, vectors) for mask in halves]
            for side in (0, 1):
                for metric, test in scores[side].items():
                    train = scores[1 - side][metric]
                    best = np.argmax(train)
                    rows.append(dict(split=rep, test_half=side, metric=metric, family=family,
                                     comparison=model, selected_model=model, selected=labels[best],
                                     selected_training_r=train[best], selected_test_r=test[best],
                                     final_model=model, final_training_r=train[last], final_test_r=test[last]))

    # Within a family, the best layer and best final output can come from different models.
    models = pd.DataFrame(rows)
    groups = models.groupby(["split", "test_half", "metric", "family"])
    winners = groups[["selected_training_r", "final_training_r"]].idxmax()
    best = models.loc[winners.selected_training_r].copy()
    best["comparison"] = best.family
    for col in ("final_model", "final_training_r", "final_test_r"):
        best[col] = models.loc[winners.final_training_r, col].to_numpy()
    results = pd.concat([models, best], ignore_index=True)
    results["paired_test_gain"] = results.selected_test_r - results.final_test_r
    results.to_csv(out / "image_disjoint_selection.csv", index=False)
    means = results.groupby(["comparison", "metric"]).agg(
        n_test_halves=("split", "size"), mean_selected_test_r=("selected_test_r", "mean"),
        mean_final_test_r=("final_test_r", "mean"), mean_paired_gain=("paired_test_gain", "mean"))
    means.to_csv(out / "image_disjoint_summary.csv")
    return means


def layer_summary(scores, means, out):
    layers = scores[scores.model_id.isin(BLOCKS)]
    rows = []
    for key, group in layers.groupby("model_id", sort=False):
        by_layer = group.set_index("layer")
        row = dict(model_id=key, blocks=BLOCKS[key])
        for metric in ("category", "item"):
            r = by_layer[f"{metric}_r"]
            row[f"{metric}_final"] = r["final"]
            if BLOCKS[key]:
                row[f"{metric}_peak"] = r.max()
                row[f"{metric}_layer"] = r.idxmax()
                row[f"{metric}_gain"] = means.at[(key, metric), "mean_paired_gain"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "layer_summary.csv", index=False)


def category_jackknife(pools, human, out):
    """Drop all category pairs incident on each omitted category, including its diagonal."""
    y = category_means(human)
    reference = category_means(pools["gpt4o_encourage"]["final"])
    rows = []
    for model, layer in MDS_SPACES.values():
        x = category_means(pools[model][layer])

        def difference(keep):
            return np.corrcoef(x[keep], y[keep])[0, 1] - np.corrcoef(reference[keep], y[keep])[0, 1]

        delta = difference(slice(None))
        omitted = [difference((CI != c) & (CJ != c)) for c in range(N_SUBTYPES)]
        se = np.sqrt(N_SUBTYPES - 1) * np.std(omitted)
        margin = t.ppf(.975, N_SUBTYPES - 1) * se
        rows.append(dict(model_id=model, layer=layer, reference="gpt4o_encourage",
                         difference=delta, minimum_delete_one=min(omitted),
                         maximum_delete_one=max(omitted), jackknife_se=se,
                         low95=delta - margin, high95=delta + margin))
    pd.DataFrame(rows).to_csv(out / "leave_one_subtype_out.csv", index=False)
