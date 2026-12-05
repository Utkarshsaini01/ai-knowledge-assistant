from __future__ import annotations

import math


def _contains_marker(text: str, marker: str) -> bool:
    """Match whole lexical phrases so '5 minutes' does not match '15 minutes'."""
    import re

    pattern = rf"(?<![a-z0-9]){re.escape(marker.casefold())}(?![a-z0-9])"
    return re.search(pattern, text.casefold()) is not None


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



def evaluate_rag_answer(
    answer: str,
    sources: list[dict],
    expected_facts: list[dict],
    unsupported_facts: list[dict] | None = None,
    abstention_markers: list[str] | None = None,
) -> dict:
    """Score answer facts, known unsupported claims, and citation-to-evidence alignment.

    Marker matching is deliberately deterministic and should be treated as a
    regression signal, not a semantic judge of answer correctness.
    """
    import re

    answer_lower = answer.casefold()
    citation_ids = [
        int(value)
        for value in re.findall(r"\[Source\s+(\d+)\]", answer, flags=re.IGNORECASE)
    ]
    valid_ids = {value for value in citation_ids if 1 <= value <= len(sources)}
    invalid_citations = sum(1 for value in citation_ids if value < 1 or value > len(sources))

    retained_fact_ids = []
    omitted_fact_ids = []
    grounded_fact_ids = []
    supported_source_ids = set()
    for fact in expected_facts:
        markers = fact.get("answer_markers", [])
        retained = any(_contains_marker(answer_lower, marker) for marker in markers)
        if not retained:
            omitted_fact_ids.append(fact["id"])
            continue
        retained_fact_ids.append(fact["id"])
        evidence_markers = fact.get("evidence_markers", [])
        supporting_ids = {
            source_id
            for source_id in valid_ids
            if any(
                _contains_marker(str(sources[source_id - 1].get("snippet", "")), marker)
                for marker in evidence_markers
            )
        }
        if supporting_ids:
            grounded_fact_ids.append(fact["id"])
            supported_source_ids.update(supporting_ids)

    unsupported_facts = unsupported_facts or []
    unsupported_fact_ids = [
        fact["id"]
        for fact in unsupported_facts
        if any(_contains_marker(answer_lower, marker) for marker in fact.get("markers", []))
    ]
    unique_valid_citations = set(valid_ids)
    citation_count = len(citation_ids)
    expected_count = len(expected_facts)
    retained_count = len(retained_fact_ids)
    abstention_markers = abstention_markers or []
    abstained = any(_contains_marker(answer_lower, marker) for marker in abstention_markers)

    return {
        "expected_fact_count": expected_count,
        "retained_fact_count": retained_count,
        "retained_fact_ids": retained_fact_ids,
        "omitted_fact_ids": omitted_fact_ids,
        "answer_recall": retained_count / expected_count if expected_count else None,
        "grounded_fact_count": len(grounded_fact_ids),
        "grounded_fact_ids": grounded_fact_ids,
        "grounded_fact_rate": len(grounded_fact_ids) / retained_count if retained_count else 0.0,
        "unsupported_fact_count": len(unsupported_fact_ids),
        "unsupported_fact_ids": unsupported_fact_ids,
        "unsupported_fact_rate": (
            len(unsupported_fact_ids) / len(unsupported_facts) if unsupported_facts else 0.0
        ),
        "citation_count": citation_count,
        "unique_valid_citation_count": len(unique_valid_citations),
        "invalid_citation_count": invalid_citations,
        "citation_validity": (
            (citation_count - invalid_citations) / citation_count if citation_count else 0.0
        ),
        "citation_precision": (
            len(supported_source_ids) / len(unique_valid_citations)
            if unique_valid_citations else 0.0
        ),
        "abstention_expected": bool(abstention_markers),
        "abstained": abstained,
        "abstention_correct": abstained if abstention_markers else None,
    }


def mean_optional_metric(results: list[dict], metric_name: str) -> float:
    """Average a metric while excluding cases where it is not applicable."""
    values = [
        result[metric_name]
        for result in results
        if result.get(metric_name) is not None
    ]
    return sum(values) / len(values) if values else 0.0
