from __future__ import annotations

import math


def evaluate_ranking(
    ranked_document_ids: list[str],
    relevant_document_ids: list[str],
    cutoffs: tuple[int, ...] = (1, 3, 5),
) -> dict:
    """Calculate binary-relevance ranking metrics for one query."""
    if not relevant_document_ids:
        raise ValueError("At least one relevant document ID is required")
    if any(k <= 0 for k in cutoffs):
        raise ValueError("Metric cutoffs must be positive integers")

    relevant = set(relevant_document_ids)
    ranked_relevant = [doc_id in relevant for doc_id in ranked_document_ids]
    relevant_ranks = [
        rank for rank, is_relevant in enumerate(ranked_relevant, start=1)
        if is_relevant
    ]
    first_rank = relevant_ranks[0] if relevant_ranks else None

    metrics = {
        "reciprocal_rank": 1.0 / first_rank if first_rank else 0.0,
        "first_relevant_rank": first_rank,
    }
    for k in cutoffs:
        relevant_in_top_k = sum(ranked_relevant[:k])
        ideal_relevant = min(len(relevant), k)
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, is_relevant in enumerate(ranked_relevant[:k], start=1)
            if is_relevant
        )
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_relevant + 1))
        metrics[f"recall_at_{k}"] = relevant_in_top_k / len(relevant)
        metrics[f"precision_at_{k}"] = relevant_in_top_k / k
        metrics[f"hit_rate_at_{k}"] = float(relevant_in_top_k > 0)
        metrics[f"ndcg_at_{k}"] = dcg / idcg if idcg else 0.0
    return metrics


def mean_metrics(results: list[dict], metric_names: tuple[str, ...]) -> dict:
    """Macro-average the requested metrics across evaluated queries."""
    if not results:
        return {name: 0.0 for name in metric_names}
    return {
        name: sum(result[name] for result in results) / len(results)
        for name in metric_names
    }


def percentile(values: list[float], percentile_value: float) -> float:
    """Return the nearest-rank percentile (1-based rank, rounded up)."""
    if not values:
        return 0.0
    if not 0 <= percentile_value <= 100:
        raise ValueError("Percentile must be between 0 and 100")
    ordered = sorted(values)
    index = max(0, math.ceil((percentile_value / 100) * len(ordered)) - 1)
    return ordered[index]
