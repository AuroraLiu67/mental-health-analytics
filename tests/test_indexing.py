from pathlib import Path

from scripts.build_index import chunk_documents, load_seed_documents


def test_seed_corpus_is_valid_and_traceable() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "knowledge"
        / "processed"
        / "seed_knowledge.jsonl"
    )
    documents = load_seed_documents(source)
    chunks = chunk_documents(documents)

    assert len(documents) >= 10
    assert len(chunks) >= len(documents)
    assert all(chunk.metadata["source_url"] for chunk in chunks)
    assert len({chunk.metadata["chunk_id"] for chunk in chunks}) == len(chunks)
