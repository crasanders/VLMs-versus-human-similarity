"""Shared utilities for the 360-rock MDS, GCM, and VLM analysis suite."""

from __future__ import annotations

import os


def pin_blas_threads(threads: str = "1") -> None:
    """Pin BLAS/OpenMP threads before importing NumPy/SciPy to avoid joblib oversubscription."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(env_var, threads)
