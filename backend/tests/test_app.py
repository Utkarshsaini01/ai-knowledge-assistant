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
    monkeypatch.setattr(api, "retrieve", lambda vector, top_k: [source])
    monkeypatch.setattr(api, "answer_with_ollama", lambda question, sources: "Employees receive 20 days. [Source 1]")
    response = client.post("/query", json={"question": "How many annual leave days?"})
    assert response.status_code == 200
    assert response.json()["answer"].startswith("Employees receive 20 days")
    assert response.json()["sources"][0]["filename"] == "handbook.txt"
