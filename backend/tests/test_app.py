from fastapi.testclient import TestClient
from app import main as api

client = TestClient(api.app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chunking_has_expected_overlap():
    chunks = api.chunk_text("abcdefghij")
    assert chunks == ["abcdefghij"]


def test_extracts_utf8_txt():
    assert api.extract_pages("hello.txt", b"hello world") == [(None, "hello world")]


def test_rejects_unsupported_file():
    try:
        api.extract_pages("file.docx", b"invalid")
        assert False, "Expected unsupported file to be rejected"
    except ValueError as exc:
        assert "Unsupported" in str(exc)


def test_query_validates_question_length():
    response = client.post("/query", json={"question": "x"})
    assert response.status_code == 422


def test_upload_txt_ingests_and_persists(monkeypatch):
    monkeypatch.setattr(api, "embed", lambda texts: [[0.0] * 384 for _ in texts])
    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "save_document", lambda filename, content_type, chunks: "test-document-id")
    response = client.post(
        "/documents",
        files={"file": ("handbook.txt", b"Annual leave is 20 days.", "text/plain")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["document_id"] == "test-document-id"
    assert payload["filename"] == "handbook.txt"
    assert payload["chunks_created"] == 1


def test_upload_rejects_unsupported_file():
    response = client.post(
        "/documents",
        files={"file": ("notes.docx", b"not supported", "application/octet-stream")},
    )
    assert response.status_code == 400


def test_query_returns_answer_and_sources(monkeypatch):
    source = {
        "document_id": "doc-1", "filename": "handbook.txt", "page": None,
        "snippet": "Annual leave is 20 days.", "similarity": 0.91,
    }
    monkeypatch.setattr(api, "embed", lambda texts: [[0.0] * 384])
    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "create_conversation", lambda: "00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr(api, "get_conversation_context", lambda conversation_id: {"summary": "", "history": []})
    monkeypatch.setattr(api, "save_conversation_turn", lambda *args: None)
    monkeypatch.setattr(api, "refresh_conversation_summary", lambda conversation_id: False)
    monkeypatch.setattr(api, "retrieve", lambda vector, top_k, question="": [source])
    monkeypatch.setattr(api, "rerank_sources", lambda question, sources, top_k: sources[:top_k])
    monkeypatch.setattr(api, "answer_with_ollama", lambda question, sources, history=None, summary="": "Employees receive 20 days. [Source 1]")
    response = client.post("/query", json={"question": "How many annual leave days?"})
    assert response.status_code == 200
    assert response.json()["answer"].startswith("Employees receive 20 days")
    assert response.json()["sources"][0]["filename"] == "handbook.txt"
    assert response.json()["conversation_id"] == "00000000-0000-0000-0000-000000000001"


def test_ensure_source_citations_does_not_attach_unrelated_sources():
    sources = [
        {"filename": "handbook.txt", "snippet": "Annual leave is 20 days."},
        {"filename": "security.txt", "snippet": "MFA is required."},
    ]
    answer = api.ensure_source_citations("Employees receive 20 days of leave.", sources)
    assert answer == "Employees receive 20 days of leave. [Source 1]"


def test_compound_answer_guard_detects_missing_second_requirement():
    question = (
        "How often must production service credentials be rotated, "
        "and what should happen if exposure is suspected?"
    )
    sources = [{
        "filename": "security.txt",
        "snippet": (
            "Production service credentials must be rotated every 90 days. "
            "Suspected credential exposure must be reported to the security team immediately."
        ),
    }]
    incomplete = "Production service credentials must be rotated every 90 days. [Source 1]"
    complete = (
        "Production service credentials must be rotated every 90 days. "
        "Suspected exposure must be reported to the security team immediately. [Source 1]"
    )

    assert api._answer_omits_multi_part_requirements(question, incomplete, sources)
    assert not api._answer_omits_multi_part_requirements(question, complete, sources)
    assert api._generated_answer_is_unhelpful(
        question, "The handbook does not specify this information.", sources
    )


def test_compound_answer_guard_rejects_abstention_when_each_ticket_rule_is_present():
    question = "How should priority-one and priority-two tickets be escalated?"
    sources = [{
        "filename": "support.txt",
        "snippet": (
            "A priority-one ticket must be escalated to the incident commander immediately. "
            "A priority-two ticket is escalated to the support lead if it remains unresolved for one business day."
        ),
    }]
    answer = "The handbook does not specify how priority-one and priority-two tickets should be escalated."

    assert api._generated_answer_is_unhelpful(question, answer, sources)


def test_ensure_source_citations_preserves_valid_model_citation():
    sources = [{"filename": "handbook.txt", "snippet": "Annual leave is 20 days."}]
    answer = api.ensure_source_citations("Employees receive 20 days. [Source 1]", sources)
    assert answer == "Employees receive 20 days. [Source 1]"


def test_ensure_source_citations_corrects_a_valid_but_weaker_model_citation():
    sources = [
        {
            "filename": "demo-handbook.txt",
            "snippet": (
                "Production deployments require passing CI checks, an approved pull request, "
                "and a rollback plan. Monitor error rate and latency after release."
            ),
        },
        {
            "filename": "demo-engineering-runbook.txt",
            "snippet": (
                "Production releases are permitted Monday through Thursday. "
                "Roll back when error rate remains above 5% for five consecutive minutes."
            ),
        },
    ]
    answer = api.ensure_source_citations(
        "Monitor error rate and latency after release. [Source 2]",
        sources,
    )

    assert answer == "Monitor error rate and latency after release. [Source 1]"


def test_ensure_source_citations_normalizes_verbose_source_labels():
    sources = [{"filename": "handbook.txt", "snippet": "Annual leave is 20 days."}]
    answer = api.ensure_source_citations(
        "Annual leave is 20 days. [Source 1: handbook.txt, page N/A]",
        sources,
    )

    assert answer == "Annual leave is 20 days. [Source 1]"


def test_ensure_source_citations_removes_unknown_source_ids():
    sources = [{"filename": "handbook.txt", "snippet": "Annual leave is 20 days."}]
    answer = api.ensure_source_citations("Employees receive 20 days. [Source 9]", sources)
    assert "[Source 9]" not in answer
    assert answer.endswith("[Source 1]")


def test_query_numbers_sources_for_ui_citations(monkeypatch):
    source = {
        "document_id": "doc-1", "filename": "handbook.txt", "page": None,
        "snippet": "Annual leave is 20 days.", "similarity": 0.91,
    }
    monkeypatch.setattr(api, "embed", lambda texts: [[0.0] * 384])
    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "create_conversation", lambda: "00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr(api, "get_conversation_context", lambda conversation_id: {"summary": "", "history": []})
    monkeypatch.setattr(api, "save_conversation_turn", lambda *args: None)
    monkeypatch.setattr(api, "refresh_conversation_summary", lambda conversation_id: False)
    monkeypatch.setattr(api, "retrieve", lambda vector, top_k, question="": [source])
    monkeypatch.setattr(api, "rerank_sources", lambda question, sources, top_k: sources[:top_k])
    monkeypatch.setattr(api, "answer_with_ollama", lambda question, sources, history=None, summary="": "20 days. [Source 1]")
    response = client.post("/query", json={"question": "How many annual leave days?"})
    assert response.status_code == 200
    assert response.json()["sources"][0]["source_id"] == 1


def test_retrieval_metrics_reward_relevant_documents_at_the_top():
    from app.evaluation import evaluate_ranking

    metrics = evaluate_ranking(
        ["relevant-a", "irrelevant", "relevant-b"],
        ["relevant-a", "relevant-b"],
    )
    assert metrics["recall_at_1"] == 0.5
    assert metrics["recall_at_3"] == 1.0
    assert metrics["reciprocal_rank"] == 1.0
    assert metrics["ndcg_at_3"] > 0.9


def test_retrieval_metrics_report_missed_relevant_documents():
    from app.evaluation import evaluate_ranking

    metrics = evaluate_ranking(["noise-a", "noise-b"], ["missing"])
    assert metrics["recall_at_5"] == 0.0
    assert metrics["hit_rate_at_5"] == 0.0
    assert metrics["reciprocal_rank"] == 0.0
    assert metrics["first_relevant_rank"] is None


def test_retrieval_metrics_reject_empty_relevance_set():
    from app.evaluation import evaluate_ranking

    try:
        evaluate_ranking(["doc-a"], [])
        assert False, "Expected empty relevance set to be rejected"
    except ValueError as exc:
        assert "relevant document" in str(exc)


def test_nearest_rank_percentile_uses_ceiling_rank():
    from app.evaluation import percentile

    assert percentile([1.0, 2.0, 3.0, 4.0], 95) == 4.0
    assert percentile([], 95) == 0.0

def test_extracts_text_from_pdf_pages(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "PDF handbook content"

    class FakeReader:
        pages = [FakePage()]

    monkeypatch.setattr(api, "PdfReader", lambda stream: FakeReader())
    assert api.extract_pages("handbook.pdf", b"%PDF-fake") == [
        (1, "PDF handbook content")
    ]

def test_reciprocal_rank_fusion_boosts_documents_found_by_both_retrievers():
    fused = api.reciprocal_rank_fusion(
        ["semantic-only", "shared", "semantic-tail"],
        ["shared", "keyword-only"],
    )
    assert fused[0]["document_id"] == "shared"
    assert fused[0]["semantic_rank"] == 2
    assert fused[0]["keyword_rank"] == 1
    assert fused[0]["retrieval_score"] > fused[1]["retrieval_score"]


def test_reciprocal_rank_fusion_deduplicates_each_ranked_list():
    fused = api.reciprocal_rank_fusion(["doc-a", "doc-a"], ["doc-b"])
    assert [item["document_id"] for item in fused] == ["doc-a", "doc-b"]
    assert fused[0]["semantic_rank"] == 1


def test_reciprocal_rank_fusion_rejects_negative_rank_constant():
    try:
        api.reciprocal_rank_fusion(["doc-a"], [], rank_constant=-1)
        assert False, "Expected a negative rank constant to be rejected"
    except ValueError as exc:
        assert "rank_constant" in str(exc)



def test_retrieve_with_cursor_exposes_stable_chunk_metadata():
    class FakeCursor:
        def __init__(self):
            self.sql = None
            self.params = None

        def execute(self, sql, params):
            self.sql = sql
            self.params = params

        def fetchall(self):
            return [(42, "doc-1", "handbook.txt", 2, "Relevant excerpt", 0.91, 0.02, "hybrid")]

    cursor = FakeCursor()
    results = api.retrieve_with_cursor(cursor, [0.0] * 384, "test query", 5)

    assert "c.id AS chunk_id" in cursor.sql
    assert results[0]["chunk_id"] == 42
    assert results[0]["document_id"] == "doc-1"
    assert results[0]["page"] == 2
    assert results[0]["snippet"] == "Relevant excerpt"
    assert results[0]["retrieval_method"] == "hybrid"



def test_rerank_sources_sorts_by_cross_encoder_score_and_limits_results(monkeypatch):
    class FakeCrossEncoder:
        def predict(self, pairs, show_progress_bar=False):
            assert len(pairs) == 3
            assert pairs[0][0] == "Which policy applies?"
            return [0.1, 0.9, 0.4]

    sources = [
        {"chunk_id": 1, "snippet": "First excerpt"},
        {"chunk_id": 2, "snippet": "Best excerpt"},
        {"chunk_id": 3, "snippet": "Middle excerpt"},
    ]
    monkeypatch.setattr(api, "cross_encoder_model", lambda: FakeCrossEncoder())

    ranked = api.rerank_sources("Which policy applies?", sources, 2)

    assert [item["chunk_id"] for item in ranked] == [2, 3]
    assert ranked[0]["rerank_score"] == 0.9
    assert ranked[0]["snippet"] == "Best excerpt"


def test_rerank_sources_returns_empty_without_loading_model(monkeypatch):
    def fail_if_loaded():
        raise AssertionError("Model should not load for an empty candidate list")

    monkeypatch.setattr(api, "cross_encoder_model", fail_if_loaded)
    assert api.rerank_sources("Any question?", [], 5) == []


def test_query_normalizes_shorthand_before_retrieval_and_reranking(monkeypatch):
    candidates = [{"chunk_id": i, "snippet": f"Excerpt {i}"} for i in range(20)]
    selected = candidates[-5:]
    calls = {}

    def fake_embed(texts):
        calls["embedded_question"] = texts[0]
        return [[0.0] * 384]

    def fake_retrieve(vector, top_k, question=""):
        calls.update(retrieve_top_k=top_k, retrieval_question=question)
        return candidates

    def fake_rerank(question, sources, top_k):
        calls.update(rerank_question=question, candidate_count=len(sources), rerank_top_k=top_k)
        return selected

    def fake_answer(question, sources, history=None, summary=""):
        calls["answer_question"] = question
        return "Grounded answer. [Source 1]"

    monkeypatch.setattr(api, "embed", fake_embed)
    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "create_conversation", lambda: "00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr(api, "get_conversation_context", lambda conversation_id: {"summary": "", "history": []})
    monkeypatch.setattr(api, "save_conversation_turn", lambda *args: None)
    monkeypatch.setattr(api, "refresh_conversation_summary", lambda conversation_id: False)
    monkeypatch.setattr(api, "retrieve", fake_retrieve)
    monkeypatch.setattr(api, "rerank_sources", fake_rerank)
    monkeypatch.setattr(api, "answer_with_ollama", fake_answer)

    original_question = "What is the acknowledgement SLA for a Sev2 alert?"
    normalized_question = "What is the acknowledgement SLA for a severity two alert?"
    response = client.post("/query", json={"question": original_question, "top_k": 5})

    assert response.status_code == 200
    assert calls == {
        "embedded_question": normalized_question,
        "retrieve_top_k": 20,
        "retrieval_question": normalized_question,
        "rerank_question": normalized_question,
        "candidate_count": 20,
        "rerank_top_k": 5,
        "answer_question": original_question,
    }
    assert len(response.json()["sources"]) == 5


def test_normalize_query_expands_severity_shorthand_case_insensitively():
    assert api.normalize_query_for_retrieval("What is the Sev2 alert SLA?") == (
        "What is the severity two alert SLA?"
    )
    assert api.normalize_query_for_retrieval("Compare SEV-1 and sev3 incidents") == (
        "Compare severity one and severity three incidents"
    )


def test_normalize_query_leaves_unrelated_terms_unchanged():
    question = "What is the acknowledgement SLA for a production alert?"
    assert api.normalize_query_for_retrieval(question) == question



def test_contextual_retrieval_query_uses_recent_turns_for_followups():
    history = [
        {"role": "user", "content": "What is the annual leave policy?"},
        {"role": "assistant", "content": "Employees receive 20 paid days."},
    ]
    query = api.build_contextual_retrieval_query("What about carry forward?", history)
    assert "annual leave policy" in query
    assert "20 paid days" in query
    assert "What about carry forward?" in query


def test_contextual_retrieval_query_keeps_standalone_question_clean():
    question = "What is the security policy?"
    assert api.build_contextual_retrieval_query(question, []) == question



def test_query_returns_404_for_unknown_conversation(monkeypatch):
    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "conversation_exists", lambda conversation_id: False)
    response = client.post(
        "/query",
        json={
            "question": "Continue our previous discussion",
            "conversation_id": "00000000-0000-0000-0000-000000000099",
        },
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found"


def test_answer_prompt_uses_history_only_as_context_not_evidence(monkeypatch):
    calls = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "The handbook does not specify carry forward. [Source 1]"}

    def fake_post(url, json, timeout):
        calls["prompt"] = json["prompt"]
        return FakeResponse()

    monkeypatch.setattr(api.httpx, "post", fake_post)
    answer = api.answer_with_ollama(
        "What about carry forward?",
        [{"filename": "handbook.txt", "page": None, "snippet": "Annual leave is 20 days."}],
        [{"role": "user", "content": "What is annual leave?"},
         {"role": "assistant", "content": "Employees receive 20 days."}],
    )
    assert "What about carry forward?" in calls["prompt"]
    assert "RECENT CONVERSATION (context only; not evidence)" in calls["prompt"]
    assert "Employees receive 20 days." in calls["prompt"]
    assert "[Source 1]" in calls["prompt"]
    assert "handbook.txt" not in calls["prompt"]
    assert "page N/A" not in calls["prompt"]
    assert "Do not repeat document titles, section headings" in calls["prompt"]
    assert "do not add adjacent policies" in calls["prompt"]
    # Abstentions describe missing evidence, so retrieved chunks must not be cited.
    assert answer == "The handbook does not specify carry forward."



def test_query_uses_saved_history_to_expand_followup_retrieval(monkeypatch):
    conversation_id = "00000000-0000-0000-0000-000000000002"
    history = [
        {"role": "user", "content": "What is the annual leave policy?"},
        {"role": "assistant", "content": "Employees receive 20 paid days."},
    ]
    calls = {}
    source = {"document_id": "doc-1", "filename": "handbook.txt",
              "page": None, "snippet": "Annual leave is 20 days.", "similarity": 0.9}

    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "conversation_exists", lambda value: True)
    monkeypatch.setattr(api, "get_conversation_context", lambda value: {"summary": "", "history": history})
    monkeypatch.setattr(api, "embed", lambda texts: calls.update(query=texts[0]) or [[0.0] * 384])
    monkeypatch.setattr(api, "retrieve", lambda vector, top_k, question="": calls.update(retrieval=question) or [source])
    monkeypatch.setattr(api, "rerank_sources", lambda question, sources, top_k: sources)
    monkeypatch.setattr(api, "answer_with_ollama", lambda question, sources, history=None, summary="": "Grounded. [Source 1]")
    monkeypatch.setattr(api, "save_conversation_turn", lambda *args: None)
    monkeypatch.setattr(api, "refresh_conversation_summary", lambda conversation_id: False)

    response = client.post(
        "/query",
        json={"question": "What about carry forward?", "conversation_id": conversation_id},
    )

    assert response.status_code == 200
    assert "annual leave policy" in calls["query"]
    assert "20 paid days" in calls["query"]
    assert "What about carry forward?" in calls["retrieval"]



def test_contextual_retrieval_query_includes_durable_summary():
    query = api.build_contextual_retrieval_query(
        "What about the exception?",
        [{"role": "user", "content": "We discussed annual leave."}],
        "User is reviewing the annual leave policy and wants exceptions clarified.",
    )
    assert "annual leave policy" in query
    assert "Recent conversation" in query
    assert "What about the exception?" in query


def test_answer_prompt_includes_summary_as_context_only(monkeypatch):
    calls = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "The handbook does not specify this. [Source 1]"}

    def fake_post(url, json, timeout):
        calls["prompt"] = json["prompt"]
        return FakeResponse()

    monkeypatch.setattr(api.httpx, "post", fake_post)
    api.answer_with_ollama(
        "What about carry forward?",
        [{"filename": "handbook.txt", "page": None, "snippet": "Annual leave is 20 days."}],
        [],
        "User is asking about the annual leave policy.",
    )
    assert "LONG-TERM CONVERSATION SUMMARY (context only; not evidence)" in calls["prompt"]
    assert "User is asking about the annual leave policy." in calls["prompt"]


def test_refresh_conversation_summary_updates_older_turns(monkeypatch):
    from contextlib import contextmanager
    from uuid import UUID

    class FakeCursor:
        rowcount = 1

        def __init__(self):
            self.executed = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            self.executed.append((sql, params))

        def fetchone(self):
            return (0,)

        def fetchall(self):
            return [
                (i, "user" if i % 2 else "assistant", f"Conversation message {i}")
                for i in range(1, 11)
            ]

    class FakeConnection:
        def __init__(self):
            self.fake_cursor = FakeCursor()

        def cursor(self):
            return self.fake_cursor

    connection = FakeConnection()

    @contextmanager
    def fake_db():
        yield connection

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Updated durable conversation memory."}

    prompts = []
    def fake_post(url, json, timeout):
        prompts.append(json["prompt"])
        return FakeResponse()

    monkeypatch.setattr(api, "db", fake_db)
    monkeypatch.setattr(api.httpx, "post", fake_post)

    updated = api.refresh_conversation_summary(UUID("00000000-0000-0000-0000-000000000001"))

    assert updated is True
    assert len(prompts) == 1
    assert "Conversation message 1" in prompts[0]
    assert "Conversation message 3" in prompts[0]
    assert "Conversation message 2" not in prompts[0]
    assert "Conversation message 4" not in prompts[0]
    assert "Assistant messages and prior summaries are deliberately excluded" in prompts[0]
    assert "Conversation message 5" not in prompts[0]
    update_sql, update_params = connection.fake_cursor.executed[-1]
    assert "summarized_through_message_id" in update_sql
    assert update_params[0] == "• Updated durable conversation memory."
    assert update_params[1] == 4


def test_refresh_conversation_summary_skips_when_recent_history_is_short(monkeypatch):
    from contextlib import contextmanager
    from uuid import UUID

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            pass

        def fetchone(self):
            return ("", 0)

        def fetchall(self):
            return [(i, "user", f"Message {i}") for i in range(1, 9)]

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

    @contextmanager
    def fake_db():
        yield FakeConnection()

    def unexpected_summary_call(*args, **kwargs):
        raise AssertionError("Summary model should not be called before enough older messages exist")

    monkeypatch.setattr(api, "db", fake_db)
    monkeypatch.setattr(api.httpx, "post", unexpected_summary_call)

    assert api.refresh_conversation_summary(UUID("00000000-0000-0000-0000-000000000001")) is False


def test_ensure_source_citations_does_not_cite_sources_for_abstentions():
    sources = [{"filename": "handbook.txt", "snippet": "Annual leave is 20 days."}]
    answer = api.ensure_source_citations(
        "The handbook does not specify a sick-leave entitlement.",
        sources,
    )
    assert answer == "The handbook does not specify a sick-leave entitlement."



def test_extractive_answer_selects_relevant_handbook_sentences_and_cites_sources():
    sources = [{
        "filename": "demo-handbook.txt",
        "snippet": (
            "Employees receive 20 days of paid annual leave per calendar year. "
            "Leave requests should be submitted at least five business days in advance. "
            "Multi-factor authentication is required for company accounts."
        ),
    }]

    answer = api.build_extractive_answer(
        "How many days of paid annual leave do employees receive each calendar year?",
        sources,
    )

    assert "20 days of paid annual leave" in answer
    assert "[Source 1]" in answer
    assert "Multi-factor authentication" not in answer
    assert "five business days" not in answer


def test_extractive_answer_handles_mfa_synonym():
    answer = api.build_extractive_answer(
        "What authentication requirement applies to company accounts?",
        [{"filename": "security.txt", "snippet": "Multi-factor authentication is required for company accounts."}],
    )
    assert "Multi-factor authentication is required" in answer


def test_extractive_answer_does_not_confuse_sick_leave_with_annual_leave():
    answer = api.build_extractive_answer(
        "How many paid sick-leave days are provided?",
        [{"filename": "handbook.txt", "snippet": "Employees receive 20 days of paid annual leave per calendar year."}],
    )
    assert "do not specify" in answer


def test_answer_with_ollama_uses_extractive_fallback_for_source_metadata(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "[Source 1: demo-handbook.txt, page N/A]"}

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    answer = api.answer_with_ollama(
        "How many days of paid annual leave do employees receive?",
        [{
            "filename": "demo-handbook.txt",
            "page": None,
            "snippet": "Employees receive 20 days of paid annual leave per calendar year.",
        }],
    )
    assert "20 days of paid annual leave" in answer
    assert "[Source 1]" in answer


def test_unhelpful_answer_detection_rejects_cross_sentence_fact_blend():
    question = "What is required for a severity-one production incident?"
    sources = [
        {
            "filename": "handbook.txt",
            "snippet": (
                "Severity-one incidents must be acknowledged within five minutes and "
                "the incident commander must be notified. "
                "All production deployments require an approved pull request and a rollback plan."
            ),
        }
    ]
    blended_answer = (
        "A rollback plan is necessary for a severity-one production incident."
    )
    assert api._generated_answer_is_unhelpful(question, blended_answer, sources)


def test_unhelpful_answer_detection_accepts_individually_supported_facts():
    question = "What are the severity-one incident and production deployment requirements?"
    sources = [
        {
            "filename": "handbook.txt",
            "snippet": (
                "Severity-one incidents must be acknowledged within five minutes and "
                "the incident commander must be notified. "
                "All production deployments require an approved pull request and a rollback plan."
            ),
        }
    ]
    answer = (
        "Severity-one incidents must be acknowledged within five minutes and the incident "
        "commander notified. Production deployments require an approved pull request and rollback plan."
    )
    assert not api._generated_answer_is_unhelpful(question, answer, sources)


def test_answer_with_ollama_falls_back_when_model_blends_unrelated_facts(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "A rollback plan is necessary for a severity-one production incident. "
                    "[Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    sources = [{
        "filename": "demo-handbook.txt",
        "page": None,
        "snippet": (
            "For a severity-one incident, the on-call engineer must acknowledge the alert "
            "within five minutes and notify the incident commander. "
            "Production deployments require an approved pull request and a rollback plan."
        ),
    }]

    answer = api.answer_with_ollama(
        "What is required for a severity-one incident?",
        sources,
    )

    assert "rollback plan" not in answer
    assert "acknowledge the alert within five minutes" in answer
    assert "[Source 1]" in answer


def test_omitted_enumerated_deployment_requirement_triggers_extractive_fallback(monkeypatch):
    question = (
        "What is required before a production deployment, and what should be monitored after release?"
    )
    source = {
        "filename": "handbook.txt",
        "page": None,
        "snippet": (
            "Production deployments require passing CI checks, an approved pull request, "
            "and a rollback plan. Monitor error rate and latency after release."
        ),
    }
    partial_answer = (
        "Before production deployment, a rollback plan should be developed and tested, "
        "and a successful CI check should be performed. After release, monitor error rate and latency."
    )

    assert api._answer_omits_enumerated_requirements(question, partial_answer, [source])

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": partial_answer}

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    answer = api.answer_with_ollama(question, [source])
    assert "passing CI checks" in answer
    assert "approved pull request" in answer
    assert "rollback plan" in answer
    assert "error rate and latency" in answer


def test_relation_question_abstains_when_concepts_appear_in_separate_sections(monkeypatch):
    question = (
        "Does the handbook require a rollback plan specifically as part of "
        "responding to a severity-one production incident?"
    )
    source = {
        "filename": "handbook.txt",
        "page": None,
        "snippet": (
            "For a severity-one production incident, the on-call engineer must "
            "acknowledge the alert within five minutes and notify the incident commander. "
            "Production deployments require an approved pull request and a rollback plan."
        ),
    }
    model_answer = (
        "Incident response requires acknowledgement within five minutes. "
        "Production deployments require an approved pull request and a rollback plan. [Source 1]"
    )

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": model_answer}

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    answer = api.answer_with_ollama(question, [source])
    assert "does not specify whether a rollback plan is part of" in answer
    assert "severity-one production incident" in answer
    assert "[Source" not in answer


def test_relation_guard_accepts_a_relationship_stated_in_one_evidence_sentence():
    question = (
        "Does the handbook require a rollback plan specifically as part of "
        "responding to a severity-one production incident?"
    )
    source = {
        "snippet": (
            "A rollback plan is part of responding to a severity-one production incident."
        )
    }
    assert api._unsupported_relation_abstention(question, [source]) is None


def test_unhelpful_answer_detection_preserves_explicit_abstention():
    assert not api._generated_answer_is_unhelpful(
        "How many paid sick-leave days are provided?",
        "The handbook does not specify paid sick-leave days.",
    )
    assert api._generated_answer_is_unhelpful(
        "What authentication requirement applies to company accounts?",
        "According to the handbook, Security applies to company accounts.",
    )


def test_unhelpful_answer_detection_rejects_wrong_annual_leave_detail_for_notice_question(monkeypatch):
    question = "How far in advance should an employee submit an annual leave request?"
    wrong_answer = "According to the handbook, employees receive 20 days of paid annual leave per calendar year."
    source = {
        "filename": "handbook.txt",
        "page": None,
        "snippet": (
            "Employees receive 20 days of paid annual leave per calendar year. "
            "Leave requests should be submitted at least five business days in advance."
        ),
    }

    assert api._generated_answer_is_unhelpful(question, wrong_answer, [source])

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": wrong_answer}

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    answer = api.answer_with_ollama(question, [source])
    assert "five business days in advance" in answer
    assert "[Source 1]" in answer


def test_unhelpful_answer_detection_rejects_claims_after_an_abstention():
    question = "How many paid sick-leave days does the employee handbook provide?"
    answer = (
        'The handbook does not specifically mention "paid sick-leave days." '
        'However, it does mention "Annual leave", which is a type of paid leave '
        "that includes time off for illness."
    )
    assert api._generated_answer_is_unhelpful(question, answer)


def test_answer_with_ollama_replaces_mixed_abstention_and_unsupported_claim(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "The handbook does not specifically mention paid sick-leave days. "
                    "However, annual leave includes time off for illness. [Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    answer = api.answer_with_ollama(
        "How many paid sick-leave days does the employee handbook provide?",
        [{
            "filename": "demo-handbook.txt",
            "page": None,
            "snippet": "Employees receive 20 days of paid annual leave per calendar year.",
        }],
    )
    assert answer == "The provided documents do not specify this information."


def test_unhelpful_answer_detection_rejects_claims_after_an_abstention():
    question = "How many paid sick-leave days does the employee handbook provide?"
    answer = (
        'The handbook does not specifically mention "paid sick-leave days." '
        'However, it does mention "Annual leave", which is a type of paid leave '
        "that includes time off for illness."
    )
    assert api._generated_answer_is_unhelpful(question, answer)


def test_answer_with_ollama_replaces_mixed_abstention_and_unsupported_claim(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "The handbook does not specifically mention paid sick-leave days. "
                    "However, annual leave includes time off for illness. [Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    answer = api.answer_with_ollama(
        "How many paid sick-leave days does the employee handbook provide?",
        [{
            "filename": "demo-handbook.txt",
            "page": None,
            "snippet": "Employees receive 20 days of paid annual leave per calendar year.",
        }],
    )
    assert answer == "The provided documents do not specify this information."


def test_numeric_evidence_guard_rejects_changed_sla():
    question = (
        "For a severity-one production incident, how quickly must the on-call "
        "engineer acknowledge the alert, and who must be notified?"
    )
    sources = [{
        "filename": "demo-handbook.txt",
        "snippet": (
            "For a severity-one production incident, the on-call engineer must "
            "acknowledge the alert within five minutes and notify the incident commander."
        ),
    }]
    assert api._generated_answer_is_unhelpful(
        question,
        "The on-call engineer must acknowledge the alert within 15 minutes.",
        sources,
    )


def test_numeric_evidence_guard_accepts_matching_quantity():
    question = "How many days of paid annual leave do employees receive each calendar year?"
    sources = [{
        "snippet": "Employees receive 20 days of paid annual leave per calendar year."
    }]
    assert not api._generated_answer_is_unhelpful(
        question,
        "Employees receive 20 days of paid annual leave per calendar year.",
        sources,
    )


def test_abstention_is_not_given_a_source_citation():
    answer = api.ensure_source_citations(
        "The provided documents do not specify this information.",
        [{"filename": "handbook.txt", "snippet": "Annual leave is 20 days."}],
    )
    assert answer == "The provided documents do not specify this information."


def test_ensure_source_citations_strips_citations_from_abstentions():
    answer = api.ensure_source_citations(
        "The provided documents do not specify this information. [Source 1]",
        [{"filename": "handbook.txt", "snippet": "Annual leave is 20 days."}],
    )
    assert answer == "The provided documents do not specify this information."


def test_delete_conversation_removes_conversation_and_returns_id(monkeypatch):
    from contextlib import contextmanager

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            assert "DELETE FROM conversations" in sql
            self.conversation_id = params[0]

        def fetchone(self):
            return (self.conversation_id,)

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

    @contextmanager
    def fake_db():
        yield FakeConnection()

    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "db", fake_db)
    conversation_id = "00000000-0000-0000-0000-000000000123"

    response = client.delete(f"/conversations/{conversation_id}")

    assert response.status_code == 200
    assert response.json() == {"deleted": True, "conversation_id": conversation_id}


def test_delete_conversation_returns_404_when_not_found(monkeypatch):
    from contextlib import contextmanager

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            assert "DELETE FROM conversations" in sql

        def fetchone(self):
            return None

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

    @contextmanager
    def fake_db():
        yield FakeConnection()

    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "db", fake_db)

    response = client.delete("/conversations/00000000-0000-0000-0000-000000000123")

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found"


def test_delete_document_removes_document_and_returns_id(monkeypatch):
    from contextlib import contextmanager

    class FakeCursor:
        rowcount = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            assert "DELETE FROM documents" in sql
            self.document_id = params[0]

        def fetchone(self):
            return (self.document_id,)

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

    @contextmanager
    def fake_db():
        yield FakeConnection()

    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "db", fake_db)
    document_id = "00000000-0000-0000-0000-000000000123"

    response = client.delete(f"/documents/{document_id}")

    assert response.status_code == 200
    assert response.json() == {"deleted": True, "document_id": document_id}


def test_delete_document_returns_404_when_document_does_not_exist(monkeypatch):
    from contextlib import contextmanager

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            pass

        def fetchone(self):
            return None

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

    @contextmanager
    def fake_db():
        yield FakeConnection()

    monkeypatch.setattr(api, "ensure_schema", lambda: None)
    monkeypatch.setattr(api, "db", fake_db)

    response = client.delete(
        "/documents/00000000-0000-0000-0000-000000000123"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"



def test_model_warmup_loads_embedding_reranker_and_ollama(monkeypatch):
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            calls.append("ollama-response-checked")

    monkeypatch.setattr(api, "embedding_model", lambda: calls.append("embedding"))
    monkeypatch.setattr(api, "cross_encoder_model", lambda: calls.append("reranker"))

    def fake_post(url, json, timeout):
        calls.append((url, json, timeout))
        return FakeResponse()

    monkeypatch.setattr(api.httpx, "post", fake_post)

    api.warmup_local_models()

    status = api.get_model_warmup_status()
    assert calls[0:2] == ["embedding", "reranker"]
    assert calls[2][0].endswith("/api/generate")
    assert calls[2][1]["keep_alive"] == "30m"
    assert calls[2][1]["options"]["num_predict"] == 1
    assert status == {
        "status": "ready",
        "embedding": "ready",
        "reranker": "ready",
        "ollama": "ready",
        "error": None,
    }


def test_model_warmup_reports_partial_when_ollama_is_unavailable(monkeypatch):
    monkeypatch.setattr(api, "embedding_model", lambda: object())
    monkeypatch.setattr(api, "cross_encoder_model", lambda: object())

    def fail_post(*args, **kwargs):
        raise api.httpx.ConnectError("Ollama is offline")

    monkeypatch.setattr(api.httpx, "post", fail_post)

    api.warmup_local_models()

    status = api.get_model_warmup_status()
    assert status["status"] == "partial"
    assert status["embedding"] == "ready"
    assert status["reranker"] == "ready"
    assert status["ollama"] == "unavailable"
    assert status["error"].startswith("ollama: ConnectError")


def test_model_status_endpoint_reports_warmup_state():
    response = client.get("/models/status")

    assert response.status_code == 200
    assert set(response.json()) == {
        "status", "embedding", "reranker", "ollama", "error"
    }


def test_extractive_answer_uses_policy_heading_context_for_annual_leave_notice():
    source = {
        "filename": "demo-handbook.txt",
        "snippet": (
            "DEMO EMPLOYEE HANDBOOK Annual leave: Employees receive 20 days of paid "
            "annual leave per calendar year. Leave requests should be submitted at "
            "least five business days in advance."
        ),
    }

    answer = api.build_extractive_answer(
        "How far in advance should an employee submit an annual leave request?",
        [source],
    )

    assert "five business days in advance" in answer
    assert "[Source 1]" in answer


def test_extractive_answer_uses_same_chunk_context_for_production_rollback():
    source = {
        "filename": "demo-engineering-runbook.txt",
        "snippet": (
            "DEMO ENGINEERING RUNBOOK Release process: Production releases are permitted "
            "Monday through Thursday. Rollback trigger: Roll back a release when the "
            "error rate remains above 5% for five consecutive minutes after deployment."
        ),
    }

    answer = api.build_extractive_answer(
        "What exact condition triggers a production rollback?",
        [source],
    )

    assert "error rate remains above 5%" in answer
    assert "five consecutive minutes" in answer
    assert "[Source 1]" in answer


def test_abstention_is_rejected_when_retrieved_evidence_answers_the_question():
    source = {
        "filename": "demo-handbook.txt",
        "snippet": (
            "DEMO EMPLOYEE HANDBOOK Annual leave: Employees receive 20 days of paid "
            "annual leave per calendar year. Leave requests should be submitted at "
            "least five business days in advance."
        ),
    }
    answer = (
        "The documents do not specify a particular advance notice requirement "
        "for submitting an annual leave request."
    )

    assert api._generated_answer_is_unhelpful(
        "How far in advance should an employee submit an annual leave request?",
        answer,
        [source],
    )


def test_abstention_is_preserved_when_only_a_different_leave_policy_is_retrieved():
    source = {
        "filename": "demo-handbook.txt",
        "snippet": (
            "Employees receive 20 days of paid annual leave per calendar year. "
            "Leave requests should be submitted at least five business days in advance."
        ),
    }
    answer = "The documents do not specify paid sick-leave days."

    assert not api._generated_answer_is_unhelpful(
        "How many paid sick-leave days are provided?",
        answer,
        [source],
    )


def test_answer_with_ollama_recovers_direct_evidence_after_model_abstention(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "The exact condition that triggers a production rollback is not "
                    "explicitly stated in the provided excerpts."
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    source = {
        "filename": "demo-engineering-runbook.txt",
        "page": None,
        "snippet": (
            "DEMO ENGINEERING RUNBOOK Release process: Production releases are permitted "
            "Monday through Thursday. Rollback trigger: Roll back a release when the "
            "error rate remains above 5% for five consecutive minutes after deployment."
        ),
    }

    answer = api.answer_with_ollama(
        "What exact condition triggers a production rollback?",
        [source],
    )

    assert "error rate remains above 5%" in answer
    assert "five consecutive minutes" in answer
    assert "[Source 1]" in answer


def test_extractive_answer_selects_one_sentence_per_compound_question_clause():
    sources = [
        {
            "filename": "demo-handbook.txt",
            "snippet": (
                "DEMO EMPLOYEE HANDBOOK Deployment: Production deployments require "
                "passing CI checks, an approved pull request, and a rollback plan. "
                "Monitor error rate and latency after release."
            ),
        },
        {
            "filename": "demo-engineering-runbook.txt",
            "snippet": (
                "DEMO ENGINEERING RUNBOOK Release process: Production releases are "
                "permitted Monday through Thursday between 10:00 and 16:00 UTC. "
                "Rollback trigger: Roll back a release when the error rate remains "
                "above 5% for five consecutive minutes after deployment."
            ),
        },
    ]

    answer = api.build_extractive_answer(
        "What is required before a production deployment, and what should be monitored after release?",
        sources,
    )

    assert "passing CI checks" in answer
    assert "approved pull request" in answer
    assert "rollback plan" in answer
    assert "Monitor error rate and latency after release" in answer
    assert "Monday through Thursday" not in answer
    assert "above 5%" not in answer
    assert answer.count("[Source 1]") == 2


def test_verbose_generation_is_rejected_when_it_exceeds_question_scope():
    question = (
        "What is required before a production deployment, and what should be monitored after release?"
    )
    answer = (
        "Production deployments require passing CI checks, an approved pull request, and a rollback plan. "
        "Monitor error rate and latency after release. "
        "Production releases are permitted Monday through Thursday. "
        "Roll back when the error rate remains above 5% for five consecutive minutes. "
        "The release owner must record the rollback outcome."
    )

    assert api._answer_exceeds_requested_scope(question, answer)


def test_citation_reassignment_splits_claims_and_ignores_model_source_hint():
    sources = [
        {
            "filename": "demo-handbook.txt",
            "snippet": (
                "DEMO EMPLOYEE HANDBOOK Deployment: Production deployments require "
                "passing CI checks, an approved pull request, and a rollback plan. "
                "Monitor error rate and latency after release."
            ),
        },
        {
            "filename": "demo-engineering-runbook.txt",
            "snippet": (
                "DEMO ENGINEERING RUNBOOK Release process: Production releases are "
                "permitted Monday through Thursday between 10:00 and 16:00 UTC."
            ),
        },
    ]
    answer = (
        "DEMO EMPLOYEE HANDBOOK Deployment: Production deployments require passing "
        "CI checks, an approved pull request, and a rollback plan. "
        "Monitor error rate and latency after release. "
        "Release process: Production releases are permitted Monday through Thursday "
        "between 10:00 and 16:00 UTC. [Source 2]"
    )

    grounded = api.ensure_source_citations(answer, sources)

    assert "Production deployments require passing CI checks" in grounded
    assert "rollback plan. [Source 1]" in grounded
    assert "latency after release. [Source 1]" in grounded
    assert "16:00 UTC. [Source 2]" in grounded
    assert grounded.count("[Source 1]") == 2
    assert grounded.count("[Source 2]") == 1
    assert "DEMO EMPLOYEE HANDBOOK" not in grounded
    assert "Deployment:" not in grounded
    assert "Release process:" not in grounded


def test_qualified_abstention_phrases_are_recognized():
    assert api._is_abstention_response(
        "The exact condition is not explicitly stated in the provided excerpts."
    )


def test_citations_are_assigned_by_sentence_level_evidence_not_chunk_overlap():
    sources = [
        {
            "filename": "demo-handbook.txt",
            "snippet": (
                "DEMO EMPLOYEE HANDBOOK Deployment: Production deployments require "
                "passing CI checks, an approved pull request, and a rollback plan. "
                "Monitor error rate and latency after release."
            ),
        },
        {
            "filename": "demo-engineering-runbook.txt",
            "snippet": (
                "DEMO ENGINEERING RUNBOOK Release process: Production releases are "
                "permitted Monday through Thursday between 10:00 and 16:00 UTC. "
                "Rollback trigger: Roll back a release when the error rate remains "
                "above 5% for five consecutive minutes after deployment. The release "
                "owner must record the rollback decision and outcome in the deployment log."
            ),
        },
    ]
    answer = (
        "Deployment: Production deployments require passing CI checks, an approved "
        "pull request, and a rollback plan. Monitor error rate and latency after release. "
        "Release process: Production releases are permitted Monday through Thursday "
        "between 10:00 and 16:00 UTC. Rollback trigger: Roll back a release when the "
        "error rate remains above 5% for five consecutive minutes after deployment. "
        "The release owner must record the rollback decision and outcome in the "
        "deployment log. [Source 2]"
    )

    grounded = api.ensure_source_citations(answer, sources)

    assert (
        "rollback plan. [Source 1] Monitor error rate and latency after release. [Source 1]"
        in grounded
    )
    assert "10:00 and 16:00 UTC. [Source 2]" in grounded
    assert "five consecutive minutes after deployment. [Source 2]" in grounded
    assert grounded.count("[Source 1]") == 2
    assert grounded.count("[Source 2]") == 3



def test_compound_severity_answer_requires_each_level_and_its_sla():
    question = "What are the triage deadlines for critical and high-severity vulnerabilities?"
    sources = [{
        "filename": "vulnerability-triage.txt",
        "snippet": (
            "Critical vulnerabilities must be triaged within 24 hours. "
            "High-severity vulnerabilities must be triaged within five business days."
        ),
    }]

    assert api._answer_omits_severity_level_requirements(
        question,
        "High-severity vulnerabilities must be triaged within five business days.",
        sources,
    )
    assert not api._answer_omits_severity_level_requirements(
        question,
        (
            "Critical vulnerabilities must be triaged within 24 hours. "
            "High-severity vulnerabilities must be triaged within five business days."
        ),
        sources,
    )


def test_extractive_fallback_returns_each_requested_severity_sla():
    question = (
        "What are the triage deadlines for critical and high-severity vulnerabilities?"
    )
    sources = [{
        "snippet": (
            "Critical vulnerabilities must be triaged within 24 hours. "
            "High-severity vulnerabilities must be triaged within five business days."
        )
    }]

    answer = api.build_extractive_answer(question, sources)

    assert "Critical vulnerabilities" in answer
    assert "24 hours" in answer
    assert "High-severity vulnerabilities" in answer
    assert "five business days" in answer
    assert answer.index("Critical vulnerabilities") < answer.index(
        "High-severity vulnerabilities"
    )


def test_answer_with_ollama_recovers_both_severity_slas_when_model_omits_one(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "High-severity vulnerabilities must be triaged within five business days. "
                    "[Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    source = {
        "filename": "vulnerability-triage.txt",
        "page": None,
        "snippet": (
            "Critical vulnerabilities must be triaged within 24 hours. "
            "High-severity vulnerabilities must be triaged within five business days."
        ),
    }

    answer = api.answer_with_ollama(
        "What are the triage deadlines for critical and high-severity vulnerabilities?",
        [source],
    )

    assert "Critical vulnerabilities" in answer
    assert "24 hours" in answer
    assert "High-severity vulnerabilities" in answer
    assert "five business days" in answer
    assert answer.count("[Source 1]") >= 1

def test_compound_evidence_guard_requires_storage_destination_and_prohibition():
    question = (
        "Where must production credentials be stored, and where must they never be committed?"
    )
    sources = [{
        "filename": "demo-security.txt",
        "snippet": (
            "Production credentials must be stored in the approved secrets manager "
            "and must never be committed to source control."
        ),
    }]

    assert api._answer_omits_compound_evidence_facts(
        question,
        "Production credentials must never be committed to source control.",
        sources,
    )
    assert not api._answer_omits_compound_evidence_facts(
        question,
        (
            "Production credentials must be stored in the approved secrets manager. "
            "They must never be committed to source control."
        ),
        sources,
    )


def test_compound_evidence_guard_requires_percentage_threshold_and_duration():
    question = (
        "What error rate triggers a production rollback, and for how long must it persist?"
    )
    sources = [{
        "filename": "demo-engineering-runbook.txt",
        "snippet": (
            "Roll back a release when the error rate remains above 5% "
            "for five consecutive minutes after deployment."
        ),
    }]

    assert api._answer_omits_compound_evidence_facts(
        question,
        "The error rate must persist for five consecutive minutes after deployment.",
        sources,
    )
    assert not api._answer_omits_compound_evidence_facts(
        question,
        (
            "Roll back when the error rate remains above 5% "
            "for five consecutive minutes after deployment."
        ),
        sources,
    )


def test_answer_with_ollama_recovers_omitted_credential_storage_destination(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "Production credentials must never be committed to source control. "
                    "[Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    source = {
        "filename": "demo-security.txt",
        "page": None,
        "snippet": (
            "Production credentials must be stored in the approved secrets manager "
            "and must never be committed to source control."
        ),
    }

    answer = api.answer_with_ollama(
        "Where must production credentials be stored, and where must they never be committed?",
        [source],
    )

    assert "approved secrets manager" in answer
    assert "never be committed to source control" in answer
    assert answer.count("[Source 1]") >= 1


def test_answer_with_ollama_recovers_omitted_rollback_percentage_threshold(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "The error rate must persist for five consecutive minutes "
                    "after deployment. [Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    source = {
        "filename": "demo-engineering-runbook.txt",
        "page": None,
        "snippet": (
            "Production release rollback trigger: Roll back a release when the error rate "
            "remains above 5% for five consecutive minutes after deployment."
        ),
    }

    answer = api.answer_with_ollama(
        "What error rate triggers a production rollback, and for how long must it persist?",
        [source],
    )

    assert "above 5%" in answer
    assert "five consecutive minutes" in answer
    assert "[Source 1]" in answer

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "High-severity vulnerabilities must be triaged within five business days. "
                    "[Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    source = {
        "filename": "vulnerability-triage.txt",
        "page": None,
        "snippet": (
            "Critical vulnerabilities must be triaged within 24 hours. "
            "High-severity vulnerabilities must be triaged within five business days."
        ),
    }

    answer = api.answer_with_ollama(
        "What are the triage deadlines for critical and high-severity vulnerabilities?",
        [source],
    )

    assert "Critical vulnerabilities" in answer
    assert "24 hours" in answer
    assert "High-severity vulnerabilities" in answer
    assert "five business days" in answer
    assert answer.count("[Source 1]") >= 1

def test_compound_evidence_guard_requires_storage_destination_and_prohibition():
    question = (
        "Where must production credentials be stored, and where must they never be committed?"
    )
    sources = [{
        "filename": "demo-security.txt",
        "snippet": (
            "Production credentials must be stored in the approved secrets manager "
            "and must never be committed to source control."
        ),
    }]

    assert api._answer_omits_compound_evidence_facts(
        question,
        "Production credentials must never be committed to source control.",
        sources,
    )
    assert not api._answer_omits_compound_evidence_facts(
        question,
        (
            "Production credentials must be stored in the approved secrets manager. "
            "They must never be committed to source control."
        ),
        sources,
    )


def test_compound_evidence_guard_requires_percentage_threshold_and_duration():
    question = (
        "What error rate triggers a production rollback, and for how long must it persist?"
    )
    sources = [{
        "filename": "demo-engineering-runbook.txt",
        "snippet": (
            "Roll back a release when the error rate remains above 5% "
            "for five consecutive minutes after deployment."
        ),
    }]

    assert api._answer_omits_compound_evidence_facts(
        question,
        "The error rate must persist for five consecutive minutes after deployment.",
        sources,
    )
    assert not api._answer_omits_compound_evidence_facts(
        question,
        (
            "Roll back when the error rate remains above 5% "
            "for five consecutive minutes after deployment."
        ),
        sources,
    )


def test_answer_with_ollama_recovers_omitted_credential_storage_destination(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "Production credentials must never be committed to source control. "
                    "[Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    source = {
        "filename": "demo-security.txt",
        "page": None,
        "snippet": (
            "Production credentials must be stored in the approved secrets manager "
            "and must never be committed to source control."
        ),
    }

    answer = api.answer_with_ollama(
        "Where must production credentials be stored, and where must they never be committed?",
        [source],
    )

    assert "approved secrets manager" in answer
    assert "never be committed to source control" in answer
    assert answer.count("[Source 1]") >= 1


def test_answer_with_ollama_recovers_omitted_rollback_percentage_threshold(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "The error rate must persist for five consecutive minutes "
                    "after deployment. [Source 1]"
                )
            }

    monkeypatch.setattr(api.httpx, "post", lambda *args, **kwargs: FakeResponse())
    source = {
        "filename": "demo-engineering-runbook.txt",
        "page": None,
        "snippet": (
            "Production release rollback trigger: Roll back a release when the error rate "
            "remains above 5% for five consecutive minutes after deployment."
        ),
    }

    answer = api.answer_with_ollama(
        "What error rate triggers a production rollback, and for how long must it persist?",
        [source],
    )

    assert "above 5%" in answer
    assert "five consecutive minutes" in answer
    assert "[Source 1]" in answer
