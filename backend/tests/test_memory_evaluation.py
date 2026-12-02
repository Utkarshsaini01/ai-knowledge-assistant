import pytest

from app.memory_evaluation import evaluate_memory_case, evaluate_memory_dataset


def test_memory_case_scores_retained_and_omitted_facts():
    result = evaluate_memory_case(
        "User prefers Pulumi with Python and has an open decision.",
        [{"id": "stack", "markers": ["Pulumi with Python"]},
         {"id": "deadline", "markers": ["Friday deadline"]}],
        [{"id": "terraform", "markers": ["chose Terraform"]}],
    )
    assert result["memory_recall"] == 0.5
    assert result["retained_fact_ids"] == ["stack"]
    assert result["omitted_fact_ids"] == ["deadline"]
    assert result["unsupported_fact_rate"] == 0.0


def test_memory_case_flags_known_unsupported_claims():
    result = evaluate_memory_case(
        "The user chose Terraform and wants a cloud deployment.",
        [{"id": "stack", "markers": ["Pulumi with Python"]}],
        [{"id": "terraform", "markers": ["chose Terraform"]},
         {"id": "cloud", "markers": ["wants a cloud deployment"]}],
    )
    assert result["memory_recall"] == 0.0
    assert result["unsupported_fact_rate"] == 1.0
    assert result["unsupported_fact_count"] == 2


def test_marker_matching_is_case_and_punctuation_insensitive():
    result = evaluate_memory_case(
        "PULUMI, with Python!",
        [{"id": "stack", "markers": ["Pulumi with Python"]}],
        [],
    )
    assert result["memory_recall"] == 1.0


def test_empty_summary_does_not_claim_fact_coverage():
    result = evaluate_memory_case(
        "",
        [{"id": "goal", "markers": ["Backend SDE-2"]}],
        [],
    )
    assert result["memory_recall"] == 0.0


def test_dataset_aggregation_uses_macro_case_averages():
    cases = [
        {"id": "a", "expected_facts": [{"id": "x", "markers": ["alpha"]}], "unsupported_facts": []},
        {"id": "b", "expected_facts": [{"id": "y", "markers": ["beta"]}], "unsupported_facts": []},
    ]
    result = evaluate_memory_dataset(cases, {"a": "alpha", "b": ""})
    assert result["case_count"] == 2
    assert result["macro_memory_recall"] == 0.5
    assert result["total_expected_facts"] == 2
    assert result["total_retained_facts"] == 1


def test_dataset_missing_summary_is_scored_as_empty():
    cases = [{"id": "a", "expected_facts": [{"id": "x", "markers": ["alpha"]}], "unsupported_facts": []}]
    result = evaluate_memory_dataset(cases, {})
    assert result["cases"][0]["memory_recall"] == 0.0


def test_short_markers_match_whole_tokens_not_substrings():
    assert evaluate_memory_case(
        "The user prefers a career in backend engineering.",
        [],
        [{"id": "c-plus-plus", "markers": ["C++"]}],
    )["unsupported_fact_count"] == 0
    assert evaluate_memory_case(
        "The user wants to work with C++.",
        [{"id": "cpp", "markers": ["C++"]}],
        [],
    )["memory_recall"] == 1.0
