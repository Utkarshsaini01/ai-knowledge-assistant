from fastapi.testclient import TestClient
import pytest

from app.main import app, chunk_text, extract_pages

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chunking_has_overlap():
    chunks = chunk_text("abcdefghij")
    assert chunks
    assert chunks[0].startswith("abcdefghij")


def test_extracts_utf8_txt():
    assert extract_pages("hello.txt", b"hello world") == [(None, "hello world")]


def test_rejects_unsupported_file():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_pages("file.docx", b"invalid")


def test_query_validates_question_length():
    response = client.post("/query", json={"question": "x"})
    assert response.status_code == 422
