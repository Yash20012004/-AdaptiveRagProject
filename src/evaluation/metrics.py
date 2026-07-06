"""
src/evaluation/metrics.py

Custom evaluation metrics for AdaptiveRAG, complementing RAGAS.

RAGAS (src/evaluation/ragas_eval.py) measures answer/context quality, but
says nothing about latency, cost, or routing correctness — and the central
empirical claim of this project (Notebook 04, Section 12) is precisely a
quality-vs-latency trade-off: AdaptiveRAG should match Always-Complex's
quality on queries that need it while matching Always-Simple's latency on
queries that don't. This module provides the metrics needed to support
that argument.

Includes:
    - latency statistics (mean, median, p95) per pipeline
    - routing accuracy (did the classifier pick the expected tier?)
    - tier distribution (what fraction of queries went to each tier?)
    - simple lexical overlap metrics (token F1, exact match) as a
      cheap sanity-check alternative to RAGAS for quick iteration
      without burning API calls
"""

from __future__ import annotations

import logging
import re
import string
from collections import Counter
from typing import List, Optional, TypedDict

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Latency metrics
# ──────────────────────────────────────────────────────────────────────────────

def latency_stats(latencies: List[float]) -> dict:
    """
    Compute summary statistics for a list of per-query latencies.

    Args:
        latencies: list of latency values in seconds, one per query

    Returns:
        Dict with mean, median, min, max, p95, and total latency

    Raises:
        ValueError: if latencies is empty
    """
    if not latencies:
        raise ValueError("Cannot compute latency stats on an empty list")

    arr = np.array(latencies)
    return {
        "mean_latency_s": round(float(arr.mean()), 4),
        "median_latency_s": round(float(np.median(arr)), 4),
        "min_latency_s": round(float(arr.min()), 4),
        "max_latency_s": round(float(arr.max()), 4),
        "p95_latency_s": round(float(np.percentile(arr, 95)), 4),
        "total_latency_s": round(float(arr.sum()), 4),
        "num_queries": len(latencies),
    }


def latency_by_tier(tiers: List[str], latencies: List[float]) -> pd.DataFrame:
    """
    Break down latency statistics by routing tier — shows, for example,
    that 'simple' queries average much lower latency than 'complex' ones,
    which is the core justification for adaptive routing in the first place.

    Args:
        tiers: list of tier labels (e.g. 'simple', 'moderate', 'complex'),
               one per query
        latencies: list of latency values in seconds, same order/length as tiers

    Returns:
        A DataFrame with one row per unique tier and columns for mean,
        median, and count

    Raises:
        ValueError: if tiers and latencies have different lengths, or
                    either is empty
    """
    if len(tiers) != len(latencies):
        raise ValueError(
            f"tiers (len={len(tiers)}) and latencies (len={len(latencies)}) "
            "must be the same length"
        )
    if not tiers:
        raise ValueError("Cannot compute latency-by-tier on empty input")

    df = pd.DataFrame({"tier": tiers, "latency_s": latencies})
    summary = (
        df.groupby("tier")["latency_s"]
        .agg(["mean", "median", "count"])
        .round(4)
        .reset_index()
    )
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Routing accuracy metrics
# ──────────────────────────────────────────────────────────────────────────────

def routing_accuracy(expected_tiers: List[str], actual_tiers: List[str]) -> dict:
    """
    Compute how often the complexity classifier routed a query to the
    expected tier, against a manually-labeled expected tier per query.

    Note: a mismatch is not automatically "wrong" — it shows where the
    classifier's judgment differs from manual labeling, which is itself
    useful diagnostic information (see Notebook 04, Section 8).

    Args:
        expected_tiers: manually-assigned expected tier per query
        actual_tiers: tier actually chosen by the classifier, same
                      order/length as expected_tiers

    Returns:
        Dict with overall match_rate (0-1) and a per-tier breakdown of
        how many expected-X queries were routed to each actual tier
        (a simple confusion-matrix-style count)

    Raises:
        ValueError: if the two lists have different lengths, or either
                    is empty
    """
    if len(expected_tiers) != len(actual_tiers):
        raise ValueError(
            f"expected_tiers (len={len(expected_tiers)}) and actual_tiers "
            f"(len={len(actual_tiers)}) must be the same length"
        )
    if not expected_tiers:
        raise ValueError("Cannot compute routing accuracy on empty input")

    matches = [e == a for e, a in zip(expected_tiers, actual_tiers)]
    match_rate = sum(matches) / len(matches)

    confusion: dict[str, Counter] = {}
    for expected, actual in zip(expected_tiers, actual_tiers):
        confusion.setdefault(expected, Counter())[actual] += 1

    return {
        "match_rate": round(match_rate, 4),
        "num_queries": len(expected_tiers),
        "num_matches": sum(matches),
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }


def tier_distribution(tiers: List[str]) -> dict:
    """
    Compute what fraction of queries were routed to each tier.

    Useful for sanity-checking that the classifier isn't, say, routing
    everything to 'complex' (which would defeat the purpose of adaptive
    routing and inflate average latency back to the Always-Complex level).

    Args:
        tiers: list of tier labels, one per query

    Returns:
        Dict mapping each unique tier to its count and fraction of total

    Raises:
        ValueError: if tiers is empty
    """
    if not tiers:
        raise ValueError("Cannot compute tier distribution on an empty list")

    counts = Counter(tiers)
    total = len(tiers)
    return {
        tier: {"count": count, "fraction": round(count / total, 4)}
        for tier, count in counts.items()
    }


# ──────────────────────────────────────────────────────────────────────────────
# Lightweight lexical metrics (no LLM call — fast iteration / sanity checks)
# ──────────────────────────────────────────────────────────────────────────────

def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for comparison."""
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(prediction: str, ground_truth: str) -> bool:
    """
    Check whether prediction exactly matches ground_truth after
    normalization (lowercase, punctuation-stripped, whitespace-collapsed).

    This is intentionally strict and will under-count correct answers that
    are phrased differently — use token_f1() for a softer comparison, and
    prefer RAGAS metrics for anything going into the final report.

    Args:
        prediction: the generated answer
        ground_truth: the reference answer

    Returns:
        True if the normalized strings are identical, else False
    """
    return _normalize_text(prediction) == _normalize_text(ground_truth)


def token_f1(prediction: str, ground_truth: str) -> float:
    """
    Compute token-level F1 overlap between a prediction and a ground truth
    answer — the same style of metric used in SQuAD-era QA evaluation.

    This is a cheap, no-API-call sanity check useful during development
    iteration (e.g. quickly checking if a prompt change broke something)
    before spending API credits on a full RAGAS run.

    Args:
        prediction: the generated answer
        ground_truth: the reference answer

    Returns:
        F1 score in [0, 1]. Returns 0.0 if either string has no tokens
        after normalization.
    """
    pred_tokens = _normalize_text(prediction).split()
    gt_tokens = _normalize_text(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    gt_counts = Counter(gt_tokens)
    overlap = sum((pred_counts & gt_counts).values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gt_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def batch_token_f1(predictions: List[str], ground_truths: List[str]) -> dict:
    """
    Compute token F1 across a batch of (prediction, ground_truth) pairs
    and summarize.

    Args:
        predictions: list of generated answers
        ground_truths: list of reference answers, same order/length

    Returns:
        Dict with mean_f1, per-example scores list, and exact_match_rate

    Raises:
        ValueError: if the two lists have different lengths, or either
                    is empty
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"predictions (len={len(predictions)}) and ground_truths "
            f"(len={len(ground_truths)}) must be the same length"
        )
    if not predictions:
        raise ValueError("Cannot compute batch token F1 on empty input")

    f1_scores = [token_f1(p, g) for p, g in zip(predictions, ground_truths)]
    exact_matches = [exact_match(p, g) for p, g in zip(predictions, ground_truths)]

    return {
        "mean_f1": round(float(np.mean(f1_scores)), 4),
        "per_example_f1": f1_scores,
        "exact_match_rate": round(sum(exact_matches) / len(exact_matches), 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Latency stats")
    print("=" * 60)
    sample_latencies = [0.8, 0.9, 1.1, 4.5, 5.2, 0.7]
    print(latency_stats(sample_latencies))

    print("\n" + "=" * 60)
    print("Latency by tier")
    print("=" * 60)
    sample_tiers = ["simple", "simple", "moderate", "complex", "complex", "simple"]
    print(latency_by_tier(sample_tiers, sample_latencies).to_string(index=False))

    print("\n" + "=" * 60)
    print("Routing accuracy")
    print("=" * 60)
    expected = ["simple", "simple", "complex", "moderate", "complex"]
    actual = ["simple", "moderate", "complex", "moderate", "complex"]
    print(routing_accuracy(expected, actual))

    print("\n" + "=" * 60)
    print("Tier distribution")
    print("=" * 60)
    print(tier_distribution(actual))

    print("\n" + "=" * 60)
    print("Token F1 / exact match")
    print("=" * 60)
    pred = "Elon Musk was born in 1971."
    gt = "Elon Musk was born on June 28, 1971."
    print(f"Prediction  : {pred}")
    print(f"Ground truth: {gt}")
    print(f"Token F1    : {token_f1(pred, gt)}")
    print(f"Exact match : {exact_match(pred, gt)}")
