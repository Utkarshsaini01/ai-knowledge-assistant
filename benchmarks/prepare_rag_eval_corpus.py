#!/usr/bin/env python3
"""Safely index the bundled RAG evaluation corpus into the local workspace.

Run from the repository root:
    python benchmarks/prepare_rag_eval_corpus.py

Only missing fixture filenames are inserted. Existing documents are never
updated or deleted, and no conversation data is touched.
"""
import json
import mimetypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import main as rag  # noqa: E402

DATASET_PATH = Path(__file__).with_name("rag_answer_quality_dataset.json")
SAMPLES_DIR = ROOT / "samples"


def main() -> int:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    required_files = dataset["required_document_filenames"]

    # Refuse paths outside the checked-in samples directory.
    sample_paths = {}
    for filename in required_files:
        path = (SAMPLES_DIR / filename).resolve()
        if path.parent != SAMPLES_DIR.resolve() or path.suffix.lower() != ".txt":
            raise ValueError(f"Invalid evaluation fixture path: {filename}")
        if not path.is_file():
            print(f"Missing evaluation fixture: {path}")
            return 2
        sample_paths[filename] = path

    rag.ensure_schema()
    with rag.db() as conn, conn.cursor() as cur:
        cur.execute("SELECT DISTINCT filename FROM documents")
        existing = {row[0] for row in cur.fetchall()}
    inserted = 0

    for filename, path in sample_paths.items():
        if filename in existing:
            print(f"Already indexed; leaving unchanged: {filename}")
            continue

        content = path.read_bytes()
        pages = rag.extract_pages(filename, content)
        chunks = []
        for page_no, page_text in pages:
            for piece in rag.chunk_text(page_text):
                chunks.append({"index": len(chunks), "page": page_no, "text": piece})

        if not chunks:
            raise RuntimeError(f"No extractable text in evaluation fixture: {filename}")

        vectors = rag.embed([chunk["text"] for chunk in chunks])
        if len(vectors) != len(chunks) or any(len(vector) != 384 for vector in vectors):
            raise RuntimeError(f"Unexpected embedding output for: {filename}")

        for chunk, vector in zip(chunks, vectors):
            chunk["embedding"] = vector

        content_type = mimetypes.guess_type(filename)[0] or "text/plain"
        document_id = rag.save_document(filename, content_type, chunks)
        inserted += 1
        print(f"Indexed {filename}: {len(chunks)} chunk(s), document_id={document_id}")

    print(
        f"Evaluation corpus ready: {len(required_files)} required document(s), "
        f"{inserted} newly indexed. Existing documents were preserved."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
