"""
src/evaluation

Evaluation utilities for AdaptiveRAG: RAGAS-based quality metrics
(faithfulness, answer relevancy, context precision/recall) plus custom
latency, routing-accuracy, and lightweight lexical metrics.

Typical usage:

    from src.evaluation.ragas_eval import evaluate_pipeline_results, compare_pipelines
    from src.evaluation.metrics import latency_stats, routing_accuracy, tier_distribution

    # After running a pipeline over a test set and collecting results:
    summary = evaluate_pipeline_results(results, pipeline_name="AdaptiveRAG")

    # Compare multiple pipelines side by side:
    comparison_df = compare_pipelines([baseline_summary, adaptive_summary])

    # Latency / routing diagnostics (no LLM calls):
    print(latency_stats([r.latency_seconds for r in results]))
    print(routing_accuracy(expected_tiers, [r.tier.value for r in results]))
"""

from src.evaluation.ragas_eval import (
    build_ragas_dataset,
    evaluate_pipeline_results,
    evaluate_per_question,
    compare_pipelines,
    compute_deltas,
    DEFAULT_METRICS,
    METRIC_NAME_MAP,
)
from src.evaluation.metrics import (
    latency_stats,
    latency_by_tier,
    routing_accuracy,
    tier_distribution,
    exact_match,
    token_f1,
    batch_token_f1,
)

__all__ = [
    "build_ragas_dataset",
    "evaluate_pipeline_results",
    "evaluate_per_question",
    "compare_pipelines",
    "compute_deltas",
    "DEFAULT_METRICS",
    "METRIC_NAME_MAP",
    "latency_stats",
    "latency_by_tier",
    "routing_accuracy",
    "tier_distribution",
    "exact_match",
    "token_f1",
    "batch_token_f1",
]
