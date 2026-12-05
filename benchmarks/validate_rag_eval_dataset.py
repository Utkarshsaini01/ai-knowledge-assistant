#!/usr/bin/env python3
"""Validate the versioned end-to-end RAG evaluation dataset and fixtures."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = Path(__file__).with_name("rag_answer_quality_dataset.json")
SAMPLES_DIR = ROOT / "samples"


def main() -> int:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    required = dataset.get("required_document_filenames", [])
    cases = dataset.get("cases", [])

    if not required or len(required) != len(set(required)):
        raise SystemExit("Required document filenames must be non-empty and unique.")
    if not cases:
        raise SystemExit("Evaluation dataset must contain at least one case.")

    missing = [name for name in required if not (SAMPLES_DIR / name).is_file()]
    if missing:
        raise SystemExit(f"Missing sample fixtures: {', '.join(missing)}")

    ids = [case.get("id") for case in cases]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise SystemExit("Evaluation case IDs must be non-empty and unique.")

    required_set = set(required)
    for case in cases:
        scoped_files = case.get("document_filenames", required)
        if not scoped_files or not set(scoped_files).issubset(required_set):
            raise SystemExit(f"Invalid document scope in case: {case['id']}")
        if not case.get("question", "").strip():
            raise SystemExit(f"Missing question in case: {case['id']}")
        for fact in case.get("expected_facts", []):
            if not fact.get("answer_markers") or not fact.get("evidence_markers"):
                raise SystemExit(f"Incomplete expected fact in case: {case['id']}")
        for fact in case.get("unsupported_facts", []):
            if not fact.get("markers"):
                raise SystemExit(f"Incomplete unsupported fact in case: {case['id']}")

    print(
        f"RAG evaluation dataset v{dataset['version']} valid: "
        f"{len(cases)} cases, {len(required)} sample documents."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
