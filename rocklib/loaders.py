"""Dataset constants and canonical loaders for the 360-rock studies."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

N_ROCKS = 360
N_SUBTYPES = 30
N_TOKENS = 12
N_IGNEOUS = 120
N_CATEGORIES = 10
EXPECTED_SUBJECTS = 253
EXPECTED_TRIALS_PER_SUBJECT = 465

ROCKS_TABLE_PATH = Path("data") / "360_rocks_table.csv"
PUBLISHED_HUMAN_MDS_PATH = Path("rotated_mds_rocks360.txt")
SIMILARITY_DATA_DIR = Path("data") / "Rocks-360 Similarity-Judgment Study" / "individual subject data"
SUPP_PATH = Path("data") / "supplementary_dimension_ratings.txt"
PROB_FILE = Path("probmatind.dat")
TRAIN_FILE = Path("traincoverage.dat")

VALID_SUBJECT_PATTERN = re.compile(r"^rocks_mds(\d+)\.txt$")


def load_rock_table(
    target_dim_columns: list[str],
    n_dimensions: int = 8,
    table_path: Path = ROCKS_TABLE_PATH,
) -> tuple[list[str], pd.DataFrame, np.ndarray]:
    """Load canonical 360 rock IDs, raw normative ratings, and z-scored padded Procrustes target."""
    table = pd.read_csv(table_path, index_col=0)
    if len(table) != N_ROCKS:
        raise ValueError(f"Expected {N_ROCKS} rows in {table_path}, found {len(table)}")

    rock_ids = [f"{row.Category[0]}_{row.Subtype}_{int(row.Token):02d}" for row in table.itertuples()]
    ratings_df = table[target_dim_columns].copy()
    if ratings_df.isna().any().any():
        raise ValueError(f"Found NaNs in target rating columns of {table_path}")

    ratings_arr = ratings_df.to_numpy(dtype=float)
    target_z = (ratings_arr - ratings_arr.mean(axis=0)) / ratings_arr.std(axis=0, ddof=0)
    target_padded = np.pad(target_z, ((0, 0), (0, n_dimensions - target_z.shape[1])))
    return rock_ids, ratings_df, target_padded


def load_igneous_rock_ids(table_path: Path = ROCKS_TABLE_PATH) -> list[str]:
    """Return the ordered 120 Igneous rock IDs from 360_rocks_table.csv."""
    table = pd.read_csv(table_path, index_col=0).iloc[:N_IGNEOUS]
    if len(table) != N_IGNEOUS or not (table["Category"] == "Igneous").all():
        raise ValueError(f"First {N_IGNEOUS} rows of {table_path} must all belong to Igneous")
    return [f"{row.Category[0]}_{row.Subtype}_{int(row.Token):02d}" for row in table.itertuples()]


def load_human_trials(sim_dir: Path = SIMILARITY_DATA_DIR) -> np.ndarray:
    """Load all valid (non-xlow) individual-subject pairwise ratings into an (N, 3) array."""
    subject_files = sorted(
        (
            (int(match.group(1)), path)
            for path in sim_dir.iterdir()
            if path.is_file() and (match := VALID_SUBJECT_PATTERN.match(path.name))
        ),
        key=lambda item: item[0],
    )
    if len(subject_files) != EXPECTED_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_SUBJECTS} non-xlow subject files in {sim_dir}, found {len(subject_files)}"
        )

    chunks = []
    for _, path in subject_files:
        arr = np.loadtxt(path)
        if arr.shape != (EXPECTED_TRIALS_PER_SUBJECT, 5):
            raise ValueError(f"Unexpected shape {arr.shape} in {path}")
        sub1 = arr[:, 0].astype(int)
        sub2 = arr[:, 1].astype(int)
        tok1 = arr[:, 2].astype(int)
        tok2 = arr[:, 3].astype(int)
        ratings = arr[:, 4].astype(float)

        if np.any((sub1 < 1) | (sub1 > N_SUBTYPES) | (sub2 < 1) | (sub2 > N_SUBTYPES)):
            raise ValueError(f"Subtype index out of range [1, {N_SUBTYPES}] in {path}")
        if np.any((tok1 < 1) | (tok1 > N_TOKENS) | (tok2 < 1) | (tok2 > N_TOKENS)):
            raise ValueError(f"Token index out of range [1, {N_TOKENS}] in {path}")

        rock_i = N_TOKENS * (sub1 - 1) + (tok1 - 1)
        rock_j = N_TOKENS * (sub2 - 1) + (tok2 - 1)
        if np.any(rock_i == rock_j):
            raise ValueError(f"Found self-pair in {path}")

        rock_a = np.minimum(rock_i, rock_j)
        rock_b = np.maximum(rock_i, rock_j)
        chunks.append(np.column_stack([rock_a, rock_b, ratings]))

    trials = np.vstack(chunks)
    if np.any((trials[:, 0] < 0) | (trials[:, 1] >= N_ROCKS) | (trials[:, 0] >= trials[:, 1])):
        raise ValueError("Invalid canonical rock pair indices in loaded trials")
    return trials


def load_mds_coords(path: Path, n_rows: int | None = None, n_dims: int | None = 8) -> np.ndarray:
    """Load MDS coordinates from either a whitespace .txt file or a Rock-indexed .csv file."""
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, index_col="Rock")
        if n_rows is not None:
            df = df.iloc[:n_rows]
        cols = [c for c in df.columns if c.startswith("Dim ")] if n_dims is None else [f"Dim {d + 1}" for d in range(n_dims)]
        return df[cols].to_numpy(dtype=float)
    arr = np.loadtxt(path)
    if n_rows is not None:
        arr = arr[:n_rows]
    return arr if n_dims is None else arr[:, :n_dims]


def load_similarity_matrix(kind: str, path: Path, rock_ids: list[str]) -> np.ndarray:
    """Load a symmetric 360x360 similarity matrix aligned to canonical rock_ids."""
    n = len(rock_ids)
    if kind == "matrix":
        S = pd.read_csv(path, header=None).to_numpy(dtype=float)
        if S.shape != (n, n):
            raise ValueError(f"Expected {(n, n)} in {path}, got {S.shape}")
        return S

    if kind == "pairs":
        df = pd.read_csv(path)
        idx_map = {rid: i for i, rid in enumerate(rock_ids)}
        r1 = df["Rock1"].map(idx_map)
        r2 = df["Rock2"].map(idx_map)
        if r1.isna().any() or r2.isna().any():
            missing = set(df.loc[r1.isna(), "Rock1"]).union(set(df.loc[r2.isna(), "Rock2"]))
            raise ValueError(f"Unmapped rock IDs in {path}: {sorted(missing)[:5]}")
        rating_col = "Model Rating" if "Model Rating" in df.columns else "ChatGPT Rating"
        vals = df[rating_col].to_numpy(dtype=float)
        S = np.full((n, n), np.nan, dtype=float)
        np.fill_diagonal(S, 9.0)
        i_arr = r1.to_numpy(dtype=int)
        j_arr = r2.to_numpy(dtype=int)
        S[i_arr, j_arr] = vals
        S[j_arr, i_arr] = vals
        return S

    raise ValueError(f"Unknown similarity format kind={kind}")


def load_supplementary_120(path: Path = SUPP_PATH) -> np.ndarray:
    """Load the 5 supplementary dimension ratings for the 120 Igneous rocks (120 x 5)."""
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) == 8 and parts[0].isdigit():
                rows.append([float(x) for x in parts])
    arr = np.asarray(rows, dtype=float)
    if arr.shape != (N_ROCKS, 8):
        raise ValueError(f"Expected {(N_ROCKS, 8)} numeric rows in {path}, got {arr.shape}")
    ign = arr[:N_IGNEOUS]
    expected_rock_num = np.arange(1, N_IGNEOUS + 1, dtype=float)
    if not np.array_equal(ign[:, 0], expected_rock_num):
        raise ValueError("First 120 rows of supplementary_dimension_ratings.txt are not rocks 1..120")
    return ign[:, 3:8].copy()
