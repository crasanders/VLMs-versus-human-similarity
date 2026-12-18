# DINOv3 and visual encoder layers

Run these commands from the repository root with Python 3.12. The analysis uses the included distances, rating data and ML-MDS coordinates. After installation it runs offline on CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r rock_layers/requirements.txt
python -m rock_layers
python -m rock_layers.check
```

The default run recomputes the similarity results, layer selection, figures, axis correlations and GCM fits. The check compares the output with the numerical results in `rock_layers/reference/` and verifies the image splits and response folds.

To estimate the three visual ML-MDS solutions from the distances as well, run

```bash
python -m rock_layers --refit --out output/rock_layers/refit
python -m rock_layers.check --out output/rock_layers/refit
```

## Results

Files are written to `output/rock_layers/` unless `--out` is specified.

| Analysis | Files |
|---|---|
| Final correlations, Figures 2 and 3 | `scores.csv` (rows with `layer=final`), `figures/category_correlations.pdf`, `figures/size_vs_correlation.pdf` |
| Category-level noise ceiling, Figure 2 | `category_ceiling.csv`, `category_ceiling_splits.csv` |
| Item ratings, Figures A1–A3 | `figures/rating_histograms.pdf`, `figures/item_correlations.pdf`, `figures/item_scatter.pdf` |
| Layer profiles, Figure A7 | `scores.csv`, `figures/layer_alignment.pdf` |
| Final and peak correlations and held-out gains, Table A7 | `layer_summary.csv`, `image_disjoint_summary.csv` |
| Image splits and selections by model and family | `image_disjoint_splits.csv`, `image_disjoint_selection.csv` |
| Alternative metrics and category effects | `scores.csv`, `leave_one_subtype_out.csv` |
| Axis correlations and GCM fits for the three visual representations and two controls, Tables 1, 2 and A4 | `axes.csv`, `fits.csv`, `behavior_summary.csv` |
| Held-out classification responses | `heldout_core.csv`, `heldout_predictions.csv` |
| ML-MDS with `--refit` | `mds_starts.csv`, `mds/` |

## Similarity and layer selection

The 360 images follow `data/360_rocks_table.csv`. The 253 retained participants provided 117,645 judgments, covering 53,798 distinct image pairs. We average repeated judgments for each pair. Item correlations use those observed pairs. Category correlations use the 465 unordered category pairs, including the diagonal. Within each category pair we average all distinct model pairs and all observed human pairs separately. For the residual analysis we center both sources on the same observed pairs.

Each encoder file in `rock_layers/data/distances/` contains rock IDs, vector lengths and 64,620 Euclidean distances per representation in SciPy `pdist` order. The three distance arrays used to fit ML-MDS are stored in double precision and the remaining distances in single precision. We map distances linearly to similarities from 9 (nearest) to 1 (farthest). The vector lengths and distances also determine cosine similarity. VLM ratings come from the runs in `output/` and the archived integer ratings in `rock_layers/data/vlm_ratings.csv.gz` for Qwen2.5-VL (3B, 7B, 32B) and Gemma 3 (4B, 12B). The GPT-4o integer condition uses the most probable digit from the baseline responses.

Blocks are numbered from one. ResNet features are spatial means. Transformer features are class tokens, with a separate DINOv3 ViT-L/16 patch mean excluding the class and register tokens. The final output includes the encoder's own pooling, normalization or projection. DINOv3 ViT-7B/16 has only a final output in this analysis.

For each of 20 splits (seed 87413), each category contributes six images to each half. We select a layer on one half and evaluate it on the other, then reverse the halves. Pairs spanning halves are excluded. Category and item selections are independent. The gain is the mean difference from the same encoder's final output on the test half.

In `image_disjoint_selection.csv` and `image_disjoint_summary.csv`, `comparison` names a model or a family (`vision_classifier`, `clip`, `dinov3`, `vlm`). For each family, we select a model and layer together and compare them with the best final output selected on the same training half. The fixed GPT-4o comparison is in the `gpt4o_encourage` rows.

## Category-level noise ceiling

For Figure 2, we split the 253 participants into groups of 126 and 127, computed the 465 category means separately in each group and correlated them. Each distinct image pair contributes once to its category mean within each group. Over 1,000 random splits (seed 20261218), the mean correlation was 0.953. The Spearman–Brown estimate of full-sample reliability was 0.976. Its square root gives the estimated ceiling for Pearson correlation, 0.988 ([van Bree et al., 2026](https://doi.org/10.1371/journal.pcbi.1014999)). This extrapolation is approximate because the groups can cover different image pairs.

The split-half correlation in [`reliability.ipynb`](../reliability.ipynb) is 0.957. That notebook averages all ratings within each category pair, so an image pair rated three times gets three times the weight of a pair rated once. Here both pairs have equal weight, as in Figure 2.

To run just this analysis, use `python -m rocklib.category_ceiling --out output/rock_layers`.

## Categorization

We fit eight-dimensional ML-MDS spaces for the two DINOv3 class tokens and ViT-H/14 classifier block 17. Each refit keeps the lowest residual sum of squares across seeds 4400–4409. The GCM uses coordinates oriented to the normative attribute ratings. Axis correlations use a further Procrustes rotation onto human ML-MDS. Human and GPT-4o (encourage middle) comparisons use the existing ML-MDS solutions.

Fivefold validation (seed 1729) holds out classification responses for 24 igneous rocks per fold, six studied and 18 new. All similarity judgments and all 30 studied exemplars remain available. The held-out predictions use the core GCM.

## Recompute the image features

This optional step downloads the pretrained weights and requires tens of GB of storage. Use a separate Python 3.12 environment for PyTorch. The extractor defaults to CUDA when available and otherwise uses CPU. The largest models require substantial memory. The Torchvision weight names are in `extract.py`. The OpenCLIP and DINOv3 checkpoint revisions and hashes are in `weights.json`.

```bash
python3.12 -m venv output/rock_layers/venv
output/rock_layers/venv/bin/python -m pip install -r rock_layers/requirements-vision.txt
output/rock_layers/venv/bin/python -m rock_layers.extract --out output/rock_layers/features
.venv/bin/python -m rock_layers.cache --features output/rock_layers/features --out output/rock_layers/distances
.venv/bin/python -m rock_layers --cache output/rock_layers/distances --out output/rock_layers/rebuilt
```

Use `--models tv_rn50,dino_l16` on the extraction command to run a subset. The cache builder needs all 14 sets of features. It verifies the 360 JPEG hashes and image order and writes a checksum manifest. Passing `--cache` automatically refits the three visual spaces. Floating-point variation across devices can affect the optimization, especially when comparing solutions from different starting points.
