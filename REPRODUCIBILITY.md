# Reproducibility Guide

Exact commands to reproduce the data collection, MDS/Procrustes analyses, GCM fits, figures, and tables reported in *Vision-language models learn the geometry of human perceptual space*.

> Run commands from the repository root. Use Python 3.10+ with `requirements.txt` unless a section specifies its own environment.

For the [DINOv3 and layer-wise comparisons](rock_layers/README.md), use the Python 3.12 environment described there. The similarity analyses, figures, ML-MDS and GCM fits can all be reproduced on CPU from the included data.

---

## 1. Similarity Rating & Embedding Collection

### GPT-4o 360-Rock Pairwise Similarity Ratings (Logprob-Weighted)
Requires `OPENAI_API_KEY` (or `openai_key.txt`):
```bash
# Baseline prompt (all 64,620 pairs -> output/baseline_360/{similarities.csv,raw_responses.jsonl})
python get_similarities.py --human_data 360 --n_trials 64620 --prompt_type base --model gpt-4o --run_name baseline_360

# Encourage-middle prompt (all 64,620 pairs -> output/encourage_middle_360/{similarities.csv,raw_responses.jsonl})
python get_similarities.py --human_data 360 --n_trials 64620 --prompt_type encourage_middle --model gpt-4o --run_name encourage_middle_360
```
*(Compress `raw_responses.jsonl` to `raw_responses.jsonl.gz` and pivot `similarities.csv` into `chatgpt_{baseline,encourage_middle}_360_similarity_matrix.csv` before running downstream `fit_mds.py` / `run_cell_subsampling_fig7.py` commands.)*

### Open-Weights VLM 360-Rock Pairwise Similarity Ratings (Ollama)
Start Ollama (`bash scripts/shell/start_ollama.sh`), then run integer-rating collection (pass `--run_name vlm_360/<model_run>` so outputs land where `fit_mds.py` and `make_category_correlation_barplot.py` expect them):
```bash
# Single model example (output/vlm_360/<run_name>/similarities.csv)
python scripts/inference/get_similarities_ollama_simple_integer.py \
    --dataset 360 --prompt_type base --model qwen2.5vl:72b-fp16 --run_name vlm_360/qwen2_5vl_72b_360

# Batch shell runners (see scripts/shell/run_ollama_models_big_integer_1..7.sh)
DATASET=360 bash scripts/shell/run_ollama_models_big_integer_7.sh
```
*(Additional provider scripts are in `scripts/inference/` for GPT-5, Anthropic, Gemini, OpenRouter, and vLLM.)*

### Fixed-Embedding Baselines (CLIP & Vision Classifiers)
Requires `torch`, `timm`, `open_clip_torch`, `scipy` (see `rocks_embeddings_generation/README.md`):
```bash
python rocks_embeddings_generation/embed_clip.py --image_folder="data/360 Rocks"
python rocks_embeddings_generation/embed_vision.py --image_folder="data/360 Rocks"
```

### GPT-4o Direct Dimension Ratings (7 Normative Dims × 360 Rocks)
Collects 2,520 logprob-weighted direct dimension ratings (`gpt-4o-2024-08-06`) and rotates all 8 GPT-4o 8D MDS solutions onto GPT-4o's own 7 dimension ratings (zero human rotation):
```bash
# Full collection + rotation + Weighted 8D GCM comparison
python collect_gpt4o_dimension_ratings.py --workers 3

# Re-run rotation and GCM comparison only (uses saved output/gpt4o_dimension_ratings/dimension_ratings_wide.csv)
python collect_gpt4o_dimension_ratings.py --rotate-only
```
- **Outputs:** `output/gpt4o_dimension_ratings/dimension_ratings_{long,wide}.csv`, `output/gpt4o_dimension_ratings/mds_rotation_gcm_comparison.csv`, `output/gpt4o_dimension_ratings/self_rotated_vs_human_mds.csv`, and `data/MDS Solutions/{ml,nonmetric}_*_onto_gpt4o7.txt`.

---

## 2. 8D MDS Fitting & Canonical Procrustes Alignment

All Procrustes rotations across the paper call the single canonical function `fit_mds.rotate_orthogonal_procrustes()`, which standardizes non-constant target dimensions during alignment and discards the scaling afterwards (strictly preserving all pairwise Euclidean distances).

### Full-Data VLM 8D MDS (ML-MDS & Nonmetric SMACOF, Rotated onto 7 Normative Human Dimensions)
```bash
# Weighted / open-weights VLMs (both ML-MDS and Nonmetric SMACOF)
python fit_mds.py vlm --rating-type weighted --method both --n-init 10

# GPT-4o argmax-integer ablation (extracts argmax 1-9 ratings from raw_responses.jsonl.gz and fits both ML-MDS & Nonmetric SMACOF)
python fit_mds.py vlm --rating-type argmax-int --method both --n-init 10
```
- **Outputs:** `data/MDS Solutions/{ml,nonmetric}_*_8d_rotated.txt`, `data/MDS Solutions/{ml,nonmetric}_argmax_int_*_8d_rotated.txt`, and `output/*_360/similarities_argmax_int.csv`.
- **Precomputed embedding & 10D MDS solutions:** `data/MDS Solutions/{ml,nonmetric}_clip_eva02_e14_plus_8d_rotated.txt`, `data/MDS Solutions/{ml,nonmetric}_resnet50_8d_rotated.txt`, and `data/MDS Solutions/ml_{encourage,baseline}_10d_raw.txt` are included in `data/MDS Solutions/` (fit with the same `fit_mds.fit_ml_mds` / `fit_mds.fit_metric_init_nonmetric_smacof` routines).

### Human, GPT-4o, and Noise-Matched GPT-4o Subsampling (10%–100% × 10 Replicates)
Fits both 8D ML-MDS and metric-initialized 8D Nonmetric SMACOF across 10%–100% data subsamples (10 replicates per level; 100% `rep00` ML-MDS is the canonical 7-normative-dimension-rotated Human 8D ML-MDS):
```bash
# Human 117,645-trial subsampling -> output/human_mds_subsampling/
python fit_mds.py subsample --source human --mds-mode both --n-reps 10 --n-init 5

# GPT-4o (encourage_middle) 64,620-pair subsampling -> output/gpt4o_mds_subsampling/
python fit_mds.py subsample --source gpt4o --mds-mode both --n-reps 10 --n-init 5

# Noisy GPT-4o simulation (T=5.5 logprob sampling on exact 117,645 human trial pairs) -> output/gpt4o_noisy_T5.5_subsampling/
python fit_mds.py subsample --source gpt4o-noisy --temperature 5.5 --mds-mode both --n-reps 10 --n-init 5
```

---

## 3. GCM Fitting (Tables & Subsampling Curves)

### Core (`P=3`) and Weighted 8D (`P=10`) GCM Fits (Table 2, Appendix Tables A2–A4 & Benchmarks)
```bash
# Table 1/2/A4 (main text): Procrustes-aligned 8D ML-MDS correlations, Core (P=3) & Weighted 8D (P=10) GCM fits
python fit_gcm.py table2 --mds-method ml

# Appendix Tables A2 & A3: Procrustes-aligned 8D Nonmetric SMACOF correlations & Core/Weighted 8D GCM fits
python fit_gcm.py table2 --mds-method nonmetric

# Full historical + nonmetric + ML-MDS benchmark suite
python fit_gcm.py benchmarks
```
- **Outputs:** `output/human_mds_subsampling/gcm/table2_ml_gcm_fits.csv`, `output/human_mds_subsampling/gcm/table2_nonmetric_gcm_fits.csv`, and `output/human_mds_subsampling/gcm/gcm_benchmarks.csv`.

### Subsampled GCM Fits & 2-Panel Comparison Plots (`BIC`, `%Var`)
```bash
# Human ML-MDS vs. Nonmetric SMACOF subsampling curves
python fit_gcm.py subsample --source human

# GPT-4o subsampling curves + Human overlay & zoomed plots
python fit_gcm.py subsample --source gpt4o

# Noisy GPT-4o (T=5.5) vs. Human & clean GPT-4o overlay plots
python fit_gcm.py subsample --source gpt4o-noisy --temperature 5.5

# Re-generate plots only from cached GCM CSVs (fast)
python fit_gcm.py subsample --source human --replot-only
python fit_gcm.py subsample --source gpt4o --replot-only
python fit_gcm.py subsample --source gpt4o-noisy --replot-only
```
- **Outputs:** `output/{human_mds_subsampling,gpt4o_mds_subsampling,gpt4o_noisy_T5.5_subsampling}/gcm/*.csv` and `.../gcm/plots/*.{png,pdf}`.

---

## 4. Manuscript Figures & Tables Map

| Manuscript Item | Description | Command / Source | Primary Output(s) |
| --- | --- | --- | --- |
| **Figure 1** (`fig:schematic`) | Conceptual pipeline & example rock-pair ratings | Static diagram | `Vision_language_models_learn_the__geometry_of_human_perceptual_space/Figures/1A.pdf`, `1B.pdf` |
| **Figures 2, 3, A1–A3 and A7, Table A7** | Category and item correlations, model size, rating distributions, scatterplots and layer profiles | [`python -m rock_layers`](rock_layers/README.md) | `output/rock_layers/figures/`, `scores.csv`, `layer_summary.csv` |
| **Category-level noise ceiling** | Pearson correlation ceiling for the 465 category pairs, estimated from 1,000 participant splits | `python -m rocklib.category_ceiling --out output/rock_layers` | `category_ceiling.csv`, `category_ceiling_splits.csv` |
| **Tables 1, 2 and A4, additional rows** | DINOv3 and ViT-H/14 block 17 axis correlations and GCM fits | `python -m rock_layers` | `output/rock_layers/axes.csv`, `output/rock_layers/fits.csv` |
| **Figure 4** (`fig:vlm_category_scatter_grid`) | Category-level scatter grid | Notebooks: `make_plots.ipynb`, `encourage_middle_plots.ipynb` | `Vision_language_models_learn_the__geometry_of_human_perceptual_space/Figures/` |
| **Figure 5** (`fig:gpt4o_procrustes_dims`) | 8D ML-MDS Procrustes alignment: GPT-4o (encourage middle) vs. Human 8D ML-MDS (7-norm-dim rotated), rock-thumbnail scatter panels | `python make_mds_correlation_plots.py` | `Figures/ml_gpt4o360_encourage_8d_onto_human_ml_norm7-dim{1..8}.png` |
| **Table 1** (`tab:procrustes_8d_all`) | Per-dimension Pearson $r$ (D1–D8 + Mean) across all models' 8D ML-MDS spaces aligned onto Human 8D ML-MDS, plus self-rotated GPT-4o rows (zero human calibration) | `python fit_gcm.py table2 --mds-method ml` | `output/gpt4o_dimension_ratings/self_rotated_vs_human_mds.csv`, `main.tex` |
| **Table 2 & Table A4** (`tab:gcm_fits`, `tab:gcm_params`) | Core ($P=3$, $w_m=1/8$) & Weighted 8D ($P=10$, $\sum w_m=1$) GCM fits + full fitted parameters ($c, \gamma, \varepsilon, w_1\text{--}w_8$) on 7-normative-dimension-rotated (or GPT-4o-7 self-rotated) 8D ML-MDS | `python fit_gcm.py table2 --mds-method ml` | `output/human_mds_subsampling/gcm/table2_ml_gcm_fits.csv` |
| **Figure 6** (`fig:gcm_scatterplots`) | 2×3 Core GCM ($P=3$) predicted vs. observed classification scatterplots on 8D ML-MDS | `python fit_gcm.py fig6 --gcm-model core` | `Figures/gcm_scatterplots_ml.{png,pdf}` |
| **Figure 7** (`fig:subsampling_ml_3way`) | Cell-based ML-MDS Core GCM ($P=3$) %Var subsampling curves on `% of 360×360 Similarity Matrix Sampled`: Noiseless GPT-4o (`10%–100%`), Noisy GPT-4o ($T=5.5$, fixed $n_{ij}=2$ draws/cell; `10%–100%`), and Human (`10%–80%` + `83.3%`). Requires `output/{gpt4o,human}_mds_subsampling/gcm/gcm_fits_all.csv`. | `python run_cell_subsampling_fig7.py --workers 10 --n-init 3 --fixed-n 2` (or `--replot-only`) | `output/cell_subsampling_fig7/cell_subsampling_summary.csv`, `Figures/gcm_core_ml_3way.png` |
| **Figures 8–9** (`fig:face_human_mds`, `fig:face_gpt4o_mds`) | Human & GPT-4o 4D MDS solutions for the 34 schematic faces (32 unique; Nosofsky, 1991). Copy `output/face_mds_gpt4o/{human,gpt4o}_mds_space.png` to `Figures/face_*.png`. | `python fast_model_face_mds.py --similarities output/gpt4o/face_similarities.csv --output-folder output/face_mds_gpt4o --model-name GPT-4o` | `output/face_mds_gpt4o/{human,gpt4o}_mds_space.png` |
| **Table 3** (`tab:face_procrustes`) | Pearson correlations (D1–D4 + Mean) between each VLM's physical-dimension-rotated 4D nonmetric MDS and Human 4D MDS across the 32 unique schematic faces | `python fast_model_face_mds.py` (Jev, Decisions, GPT-4o) | `output/face_mds*/{jev,decisions,gpt4o}_vs_human_mds_correlations.csv`, `main.tex` |
| **Table 4 & Table A5** (`tab:face_gcm_fits`, `tab:face_gcm_params`) | Core ($P=3$, $w_m=1/4$) & Weighted 4D ($P=6$, $\sum w_m=1$) probit GCM fits + full fitted parameters ($c, b, \sigma, w_1\text{--}w_4$) for Human, GPT-4o, GPT-6 Luna (Decisions), and Jev 4D face MDS (All Subjects, $N_i=160$) | `python fast_model_face_gcm.py` | `output/face_mds/gcm_summary.csv`, `output/face_mds/gcm_predictions.csv`, `main.tex` |
| **Table A1** (`tab:procrustes_10d_gpt`) | 10D GPT-4o ML-MDS Procrustes correlations onto Human 8D ML-MDS | `fit_mds.rotate_orthogonal_procrustes()` on `data/MDS Solutions/ml_{encourage,baseline}_10d_raw.txt` | `main.tex` |
| **Figure A4** (`fig:gpt4o_procrustes_dims_10`) | 10D ML-MDS Procrustes alignment: GPT-4o (encourage middle, 10D) vs. Human 8D ML-MDS | `python make_mds_correlation_plots.py --model-mds "data/MDS Solutions/ml_encourage_10d_raw.txt" --prefix ml_gpt4o360_encourage_10d_onto_human_ml_norm7` | `Figures/ml_gpt4o360_encourage_10d_onto_human_ml_norm7-dim{1..8}.png` |
| **Figure A5** (`fig:gcm_scatterplots_supl`) | 2×3 Weighted 8D GCM ($P=10$) predicted vs. observed classification scatterplots on 7-normative-dimension-rotated 8D ML-MDS | `python fit_gcm.py fig6 --gcm-model weighted8d` | `Figures/gcm_scatterplots_w8d_ml.{png,pdf}` |
| **Tables A2–A3** (`tab:nonmetric_procrustes`, `tab:nonmetric_gcm_fits`) | Nonmetric MDS Procrustes correlations (vs. Human 8D nonmetric MDS `rep00`, incl. self-rotated GPT-4o) & Core ($P=3$) / Weighted 8D ($P=10$) GCM fits on 7-normative-dimension-rotated nonmetric MDS | `python fit_gcm.py table2 --mds-method nonmetric` | `output/human_mds_subsampling/gcm/table2_nonmetric_gcm_fits.csv`, `output/gpt4o_dimension_ratings/self_rotated_vs_human_mds.csv` |
| **Figure A6** (`fig:gcm_scatterplots_selfrot`) | 1×2 Weighted 8D GCM ($P=10$) scatterplots for GPT-4o 8D ML-MDS rotated onto GPT-4o's own 7 direct dimension ratings | `python fit_gcm.py fig6 --gcm-model weighted8d --panel-set self-rot` | `Figures/gcm_scatterplots_gpt4o_selfrot_w8d.{png,pdf}` |
| **Table A6** (`tab:model_characteristics`) | Inventory of all evaluated models across Experiments 1 & 2 (checkpoints, architectures, parameter counts, release dates, pretraining datasets) | Verified from `embed_clip.py`, `embed_vision.py`, `fast_model_face_similarities.py`, and model technical reports | `main.tex` |
| **Subsampled MDS Diagnostics** | 2×2 rock-thumbnail MDS plots, pairwise distance & normative-dim correlation diagnostics | `python plot_subsampled_mds.py --mode ml --pct 100 --rep 0` | `output/human_mds_subsampling/plots/ml_pct100_rep00/` |

---

## 5. External Generalizability Benchmark: Nosofsky (1991) 34 Schematic Faces

```bash
# 1. Generate the 34 schematic face stimuli -> data/34 Faces/
python generate_faces.py

# 2. Collect pairwise face similarity ratings (496 unique pairs)
python get_face_similarities.py                          # GPT-4o -> output/gpt4o/face_similarities.csv
python fast_model_face_similarities.py --api jev         # Jev -> output/jev/face_similarities.csv
python fast_model_face_similarities.py --api openai      # Decisions (gpt-6-luna) -> output/openai_decisions/face_similarities.csv

# 3. Fit 4D nonmetric MDS and align via canonical fit_mds.rotate_orthogonal_procrustes()
python fast_model_face_mds.py --similarities output/jev/face_similarities.csv --output-folder output/face_mds --model-name Jev
python fast_model_face_mds.py --similarities output/gpt4o/face_similarities.csv --output-folder output/face_mds_gpt4o --model-name GPT-4o
python fast_model_face_mds.py --similarities output/openai_decisions/face_similarities.csv --output-folder output/face_mds_decisions --model-name Decisions

# 4. Fit Core (P=3) and Weighted 4D (P=6) probit GCM to All-Subjects face classification data
python fast_model_face_gcm.py                            # Human, GPT-4o, Decisions, Jev -> output/face_mds/gcm_summary.csv

# 5. Direct VLM face classification baseline
python fast_model_face_classification.py                 # -> output/jev/face_classifications.csv
```
