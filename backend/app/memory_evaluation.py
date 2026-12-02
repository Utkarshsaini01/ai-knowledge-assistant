"""Deterministic scoring helpers for synthetic conversation-memory evaluations."""

import re
from statistics import mean


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _contains_marker(text: str, markers: list[str]) -> bool:
    normalized = _normalize(text)
    return any(f" {_normalize(marker)} " in f" {normalized} " for marker in markers if marker.strip())


def evaluate_memory_case(
    summary: str,
    expected_facts: list[dict],
    unsupported_facts: list[dict],
) -> dict:
    """Score fact retention and known unsupported-claim markers.

    Each fact is represented by a list of acceptable lexical markers. This is
    intentionally deterministic; it is a regression signal, not a semantic
    truth judge.
    """
    retained = [
        fact["id"] for fact in expected_facts
        if _contains_marker(summary, fact["markers"])
    ]
    omitted = [
        fact["id"] for fact in expected_facts
        if fact["id"] not in retained
    ]
    unsupported = [
        fact["id"] for fact in unsupported_facts
        if _contains_marker(summary, fact["markers"])
    ]
    expected_count = len(expected_facts)
    unsupported_count = len(unsupported_facts)
    return {
        "expected_fact_count": expected_count,
        "retained_fact_count": len(retained),
        "retained_fact_ids": retained,
        "omitted_fact_ids": omitted,
        "memory_recall": len(retained) / expected_count if expected_count else 1.0,
        "unsupported_fact_count": len(unsupported),
        "unsupported_fact_ids": unsupported,
        "unsupported_fact_rate": len(unsupported) / unsupported_count if unsupported_count else 0.0,
    }


def evaluate_memory_dataset(cases: list[dict], summaries: dict[str, str]) -> dict:
    """Aggregate case-level deterministic scores using macro averages."""
    results = []
    for case in cases:
        summary = summaries.get(case["id"], "")
        score = evaluate_memory_case(
            summary,
            case.get("expected_facts", []),
            case.get("unsupported_facts", []),
        )
        results.append({"id": case["id"], **score})

    return {
        "case_count": len(results),
        "macro_memory_recall": mean([item["memory_recall"] for item in results]) if results else 0.0,
        "macro_unsupported_fact_rate": mean([item["unsupported_fact_rate"] for item in results]) if results else 0.0,
        "total_expected_facts": sum(item["expected_fact_count"] for item in results),
        "total_retained_facts": sum(item["retained_fact_count"] for item in results),
        "total_unsupported_fact_matches": sum(item["unsupported_fact_count"] for item in results),
        "cases": results,
    }
