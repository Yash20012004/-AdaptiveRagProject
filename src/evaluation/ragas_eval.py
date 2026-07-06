"""
src/evaluation/ragas_eval.py

RAGAS-based evaluation utilities for AdaptiveRAG.

RAGAS (Retrieval-Augmented Generation Assessment) provides reference-free
metrics for RAG pipelines:

    faithfulness       — is the answer grounded in the retrieved context?
                          (penalizes hallucination)
    answer_relevancy   — does the answer actually address the question?
    context_precision  — are the retrieved chunks actually useful, or
                          mostly noise?
    context_recall     — did retrieval surface everything needed to
                          answer, judged against a ground-truth answer?

This module wraps RAGAS so every notebook/script in the project evaluates
pipelines the same way, with the same metric set, producing directly
comparable numbers across Notebooks 01-04.

Usage:
    from src.evaluation.ragas_eval import evaluate_pipeline_results

    scores = evaluate_pipeline_results(results, pipeline_name="AdaptiveRAG")
    print(scores)
"""

from __future__ import annotations

import logging
from typing import List, Optional, TypedDict

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Result schema
# ──────────────────────────────────────────────────────────────────────────────

class PipelineResult(TypedDict):
    """
    Minimal shape expected for each item passed to evaluate_pipeline_results().

    This matches what AdaptiveRAGResult, MultiHopResult, and the tier
    pipeline functions in src/retrieval/ and src/adaptive/ already produce
    (as .question/.answer/.contexts or dict equivalents), so callers
    typically don't need to reshape anything — just collect results into
    a list and pass them straight in.
    """

    question: str
    answer: str
    contexts: List[str]
    ground_truths: List[str]


DEFAULT_METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

METRIC_NAME_MAP = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "context_precision": context_precision,
    "context_recall": context_recall,
}


# ──────────────────────────────────────────────────────────────────────────────
# Core evaluation
# ──────────────────────────────────────────────────────────────────────────────

def build_ragas_dataset(results: List[PipelineResult]) -> Dataset:
    """
    Convert a list of pipeline results into a HuggingFace Dataset in the
    shape RAGAS expects.

    Args:
        results: list of dicts (or dict-like objects), each with keys
                 'question', 'answer', 'contexts' (list[str]), and
                 'ground_truths' (list[str])

    Returns:
        A datasets.Dataset ready to pass to ragas.evaluate()

    Raises:
        ValueError: if results is empty, or if any item is missing a
                    required key
    """
    if not results:
        raise ValueError("Cannot build a RAGAS dataset from an empty results list")

    required_keys = {"question", "answer", "contexts", "ground_truths"}
    for i, r in enumerate(results):
        missing = required_keys - set(r.keys())
        if missing:
            raise ValueError(
                f"Result at index {i} is missing required key(s): {missing}. "
                f"Got keys: {list(r.keys())}"
            )

    return Dataset.from_dict(
        {
            "question": [r["question"] for r in results],
            "answer": [r["answer"] for r in results],
            "contexts": [r["contexts"] for r in results],
            "reference": [" ".join(r["ground_truths"]) for r in results],
        }
    )


def evaluate_pipeline_results(
    results: List[PipelineResult],
    pipeline_name: str = "unnamed_pipeline",
    metrics: Optional[list] = None,
) -> dict:
    """
    Run RAGAS evaluation over a list of pipeline results and return mean
    scores in a flat dict, ready to save to JSON or compare across pipelines.

    Args:
        results: list of dicts with 'question', 'answer', 'contexts',
                 'ground_truths' — typically collected by running a
                 pipeline (e.g. AdaptiveRAG.run_batch()) over a test set
        pipeline_name: label stored under the 'pipeline' key, used when
                       comparing multiple pipelines side-by-side later
        metrics: list of RAGAS metric objects to compute. Defaults to all
                 four standard metrics (faithfulness, answer_relevancy,
                 context_precision, context_recall) if not provided.

    Returns:
        Flat dict: {'pipeline': pipeline_name, '<metric_name>': mean_score, ...}

    Raises:
        ValueError: if results is empty
    """
    if not results:
        raise ValueError("Cannot evaluate an empty results list")

    metrics = metrics or DEFAULT_METRICS

    logger.info(
        f"Evaluating {len(results)} result(s) for pipeline '{pipeline_name}' "
        f"with {len(metrics)} metric(s)..."
    )

    dataset = build_ragas_dataset(results)
    from langchain_community.llms import Ollama
    llm = Ollama(
        model="llama3.1:8b",
        temperature=0
    )
    from langchain_community.embeddings import HuggingFaceEmbeddings
    embedding_model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    model_kwargs={'device': 'cpu'},   # change to 'cuda' if GPU available
    encode_kwargs={'normalize_embeddings': True}
    )
    ragas_scores = evaluate(dataset=dataset, metrics=metrics,llm= llm,embeddings=embedding_model)
    scores_df = ragas_scores.to_pandas()

    metric_names = [m.name for m in metrics]
    summary = {"pipeline": pipeline_name}
    for name in metric_names:
        if name in scores_df.columns:
            summary[name] = float(scores_df[name].mean())
        else:
            logger.warning(f"Metric '{name}' not found in RAGAS output columns")

    logger.info(f"Evaluation complete for '{pipeline_name}': {summary}")
    return summary


def evaluate_per_question(
    results: List[PipelineResult],
    metrics: Optional[list] = None,
) -> pd.DataFrame:
    """
    Run RAGAS evaluation and return per-question scores (not aggregated),
    useful for the kind of breakdown table used in Notebook 03/04 to see
    where a pipeline specifically struggles (e.g. multi-hop questions).

    Args:
        results: list of dicts with 'question', 'answer', 'contexts',
                 'ground_truths'
        metrics: list of RAGAS metric objects. Defaults to all four
                 standard metrics if not provided.

    Returns:
        A pandas DataFrame with one row per question and one column per
        metric, plus a 'question' column for readability

    Raises:
        ValueError: if results is empty
    """
    if not results:
        raise ValueError("Cannot evaluate an empty results list")

    metrics = metrics or DEFAULT_METRICS

    dataset = build_ragas_dataset(results)
    from langchain_community.llms import Ollama
    llm = Ollama(
        model="llama3.1:8b",
        temperature=0
    )
    from langchain_community.embeddings import HuggingFaceEmbeddings
    embedding_model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    model_kwargs={'device': 'cpu'},   # change to 'cuda' if GPU available
    encode_kwargs={'normalize_embeddings': True}
    )
    ragas_scores = evaluate(dataset=dataset, metrics=metrics,llm= llm,embeddings=embedding_model)
    scores_df = ragas_scores.to_pandas()

    # Attach question text for readability (RAGAS output already includes
    # 'question' as a column in most versions, but we set it explicitly
    # to guarantee alignment with the input order)
    scores_df["question"] = [r["question"] for r in results]

    metric_names = [m.name for m in metrics]
    return scores_df[["question"] + [m for m in metric_names if m in scores_df.columns]]


# ──────────────────────────────────────────────────────────────────────────────
# Comparison across multiple pipelines
# ──────────────────────────────────────────────────────────────────────────────

def compare_pipelines(pipeline_summaries: List[dict]) -> pd.DataFrame:
    """
    Build a side-by-side comparison table from multiple
    evaluate_pipeline_results() outputs.

    Args:
        pipeline_summaries: list of dicts, each produced by
                             evaluate_pipeline_results() (must each have a
                             'pipeline' key plus shared metric keys)

    Returns:
        A pandas DataFrame with one row per pipeline, suitable for
        printing directly in a report or notebook

    Raises:
        ValueError: if pipeline_summaries is empty
    """
    if not pipeline_summaries:
        raise ValueError("Cannot compare an empty list of pipeline summaries")

    return pd.DataFrame(pipeline_summaries)


def compute_deltas(
    baseline_summary: dict,
    comparison_summary: dict,
    metric_keys: Optional[List[str]] = None,
) -> dict:
    """
    Compute the per-metric difference between two pipeline summaries
    (e.g. AdaptiveRAG vs Baseline), useful for the "▲ Delta" row pattern
    used in Notebooks 02-04.

    Args:
        baseline_summary: output of evaluate_pipeline_results() for the
                           baseline pipeline
        comparison_summary: output of evaluate_pipeline_results() for the
                             pipeline being compared against baseline
        metric_keys: which metric keys to diff. Defaults to all keys
                     shared between both summaries except 'pipeline'.

    Returns:
        Dict of {metric_name: comparison_value - baseline_value}, plus a
        'pipeline' key labeling this as a delta row

    Raises:
        ValueError: if no shared metric keys exist between the two summaries
    """
    shared_keys = (set(baseline_summary.keys()) & set(comparison_summary.keys())) - {"pipeline"}
    keys_to_diff = metric_keys or sorted(shared_keys)

    if not keys_to_diff:
        raise ValueError(
            "No shared metric keys found between baseline_summary and "
            "comparison_summary to compute deltas for"
        )

    deltas = {
        "pipeline": f"Δ ({comparison_summary.get('pipeline', 'comparison')} "
        f"vs {baseline_summary.get('pipeline', 'baseline')})"
    }
    for key in keys_to_diff:
        if key in baseline_summary and key in comparison_summary:
            deltas[key] = round(comparison_summary[key] - baseline_summary[key], 4)

    return deltas


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Minimal fake results — no LLM/API calls needed to test the plumbing,
    # since RAGAS itself calls an LLM internally for some metrics. This
    # self-test just exercises dataset construction, not live scoring.
    fake_results = [
        {
            "question": "When was Elon Musk born?",
            "answer": "Elon Musk was born on June 28, 1971.",
            "contexts": ["Elon Musk was born on June 28, 1971, in Pretoria, South Africa."],
            "ground_truths": ["Elon Musk was born on June 28, 1971."],
        },
        {
            "question": "What does SpaceX aim to achieve?",
            "answer": "SpaceX aims to reduce space transportation costs to enable Mars colonization.",
            "contexts": ["SpaceX was founded with the goal of reducing space transportation costs."],
            "ground_truths": ["SpaceX aims to reduce space transportation costs to enable the colonization of Mars."],
        },
    ]

    print("Testing build_ragas_dataset() (no API calls)...")
    ds = build_ragas_dataset(fake_results)
    print(ds)

    print("\nTesting compute_deltas() with fake summaries (no API calls)...")
    baseline = {"pipeline": "Baseline", "faithfulness": 0.70, "answer_relevancy": 0.65}
    adaptive = {"pipeline": "AdaptiveRAG", "faithfulness": 0.85, "answer_relevancy": 0.80}
    print(compute_deltas(baseline, adaptive))

    print(
        "\nNote: evaluate_pipeline_results() and evaluate_per_question() call "
        "RAGAS, which calls an LLM internally — run those with a real "
        "OPENAI_API_KEY set to test live scoring."
    )
