from app.evaluation import evaluate_rag_answer, mean_optional_metric


def test_rag_evaluation_scores_answer_recall_and_supported_citations():
    result = evaluate_rag_answer(
        "Employees receive 20 days of paid annual leave. [Source 1]",
        [
            {"snippet": "Employees receive 20 days of paid annual leave per calendar year."},
            {"snippet": "Multi-factor authentication is required."},
        ],
        [
            {
                "id": "annual-leave",
                "answer_markers": ["20 days"],
                "evidence_markers": ["20 days of paid annual leave"],
            }
        ],
        unsupported_facts=[{"id": "wrong-leave", "markers": ["30 days"]}],
    )

    assert result["answer_recall"] == 1.0
    assert result["grounded_fact_rate"] == 1.0
    assert result["citation_validity"] == 1.0
    assert result["citation_precision"] == 1.0
    assert result["unsupported_fact_rate"] == 0.0


def test_rag_evaluation_detects_omissions_unsupported_claims_and_bad_citations():
    result = evaluate_rag_answer(
        "Employees receive 30 days. [Source 2] [Source 9]",
        [
            {"snippet": "Employees receive 20 days of paid annual leave."},
            {"snippet": "Multi-factor authentication is required."},
        ],
        [
            {
                "id": "annual-leave",
                "answer_markers": ["20 days"],
                "evidence_markers": ["20 days of paid annual leave"],
            }
        ],
        unsupported_facts=[{"id": "wrong-leave", "markers": ["30 days"]}],
    )

    assert result["answer_recall"] == 0.0
    assert result["omitted_fact_ids"] == ["annual-leave"]
    assert result["unsupported_fact_ids"] == ["wrong-leave"]
    assert result["invalid_citation_count"] == 1
    assert result["citation_validity"] == 0.5
    assert result["citation_precision"] == 0.0


def test_rag_evaluation_checks_abstention_for_unanswerable_questions():
    result = evaluate_rag_answer(
        "The handbook does not specify a sick-leave entitlement.",
        [],
        [],
        abstention_markers=["does not specify", "not specified"],
    )

    assert result["answer_recall"] is None
    assert result["abstention_expected"] is True
    assert result["abstained"] is True
    assert result["abstention_correct"] is True


def test_rag_evaluation_does_not_mark_unanswerable_case_as_correct_abstention_when_answered():
    result = evaluate_rag_answer(
        "Employees receive 10 sick days.",
        [],
        [],
        unsupported_facts=[{"id": "invented-sick-leave", "markers": ["10 sick days"]}],
        abstention_markers=["does not specify", "not specified"],
    )

    assert result["abstained"] is False
    assert result["abstention_correct"] is False
    assert result["unsupported_fact_ids"] == ["invented-sick-leave"]


def test_mean_optional_metric_ignores_not_applicable_cases():
    assert mean_optional_metric(
        [{"answer_recall": 1.0}, {"answer_recall": None}, {"answer_recall": 0.5}],
        "answer_recall",
    ) == 0.75
