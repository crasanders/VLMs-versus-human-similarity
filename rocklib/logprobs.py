"""OpenAI logprob parsing and raw response stream utilities (1-9 rating scale)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

NUMBER_MAP_PATH = Path("number_map.json")
VALID_DIGITS = {str(d): d for d in range(1, 10)}


def load_number_map(path: Path = NUMBER_MAP_PATH) -> dict[str, int]:
    """Load multilingual number-word to integer mapping."""
    return json.loads(path.read_text(encoding="utf-8"))


def ratings_from_top_logprobs(
    top_logprobs: list[dict],
    number_map: dict[str, int],
) -> tuple[float, int]:
    """Compute logprob-weighted average (matching get_similarities.py) and argmax integer in 1..9."""
    ratings = np.arange(1, 10, dtype=float)
    weights = np.zeros(9, dtype=float)
    best_digit = 0
    best_lp = -np.inf

    for entry in top_logprobs:
        tok_raw = entry["token"]
        lp = float(entry["logprob"])
        if tok_raw in VALID_DIGITS and lp > best_lp:
            best_lp = lp
            best_digit = VALID_DIGITS[tok_raw]

        tok = tok_raw.strip().lower()
        mapped = number_map.get(tok, tok)
        try:
            idx = int(mapped) - 1
            if 0 <= idx < 9:
                weights[idx] += float(np.exp(lp))
        except Exception:
            continue

    weighted_avg = float(np.average(ratings, weights=weights)) if weights.sum() > 0 else float("nan")
    if best_digit == 0 and weights.sum() > 0:
        best_digit = int(np.argmax(weights)) + 1
    return weighted_avg, int(best_digit)


def extract_argmax_int_from_raw(raw_jsonl_gz: Path) -> tuple[dict[int, int], dict[str, int]]:
    """Extract highest-probability valid digit token ('1'-'9') per pair index from raw_responses.jsonl.gz."""
    ratings: dict[int, int] = {}
    stats = {
        "n_records": 0,
        "n_exact_ties_at_max": 0,
        "n_diff_from_sampled": 0,
        "n_stripped_fallback": 0,
        "n_missing_digit": 0,
    }

    with gzip.open(raw_jsonl_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            idx = int(rec["index"])
            choice = rec["response"]["choices"][0]
            top_lps = choice["logprobs"]["content"][0]["top_logprobs"]
            sampled = str(choice["message"]["content"]).strip()

            digit_entries: list[tuple[int, float]] = []
            for entry in top_lps:
                tok = entry["token"]
                if tok in VALID_DIGITS:
                    digit_entries.append((VALID_DIGITS[tok], float(entry["logprob"])))

            if not digit_entries:
                for entry in top_lps:
                    tok = str(entry["token"]).strip()
                    if tok in VALID_DIGITS:
                        digit_entries.append((VALID_DIGITS[tok], float(entry["logprob"])))
                if digit_entries:
                    stats["n_stripped_fallback"] += 1

            if not digit_entries:
                stats["n_missing_digit"] += 1
                raise ValueError(f"No valid digit token 1-9 found in top_logprobs for index={idx} in {raw_jsonl_gz}")

            # Python's max() returns the first element achieving the maximum -> breaks exact ties by API order.
            best_digit, best_lp = max(digit_entries, key=lambda item: item[1])
            n_at_max = sum(1 for _, lp in digit_entries if lp == best_lp)
            if n_at_max > 1:
                stats["n_exact_ties_at_max"] += 1
            if sampled != str(best_digit):
                stats["n_diff_from_sampled"] += 1

            ratings[idx] = best_digit
            stats["n_records"] += 1

    return ratings, stats


def load_logprob_matrix_from_raw(raw_jsonl_gz: Path, n_pairs: int) -> np.ndarray:
    """Stream raw_responses.jsonl.gz into an (n_pairs, 9) array of max logprobs per digit 1..9.

    Digits absent from top_logprobs (top-20) are floored at -50.0 (negligible mass under softmax).
    """
    lps_by_idx = np.full((n_pairs, 9), -50.0, dtype=float)
    with gzip.open(raw_jsonl_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec_idx = int(rec["index"])
            for entry in rec["response"]["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
                tok = entry["token"]
                if tok in VALID_DIGITS:
                    d = VALID_DIGITS[tok] - 1
                    lp = float(entry["logprob"])
                    if lp > lps_by_idx[rec_idx, d]:
                        lps_by_idx[rec_idx, d] = lp
    return lps_by_idx
