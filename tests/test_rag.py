from types import SimpleNamespace

from src.rag_service import RagService


class FakeVectorStore:
    def __init__(self) -> None:
        self.filters = []

    def similarity_search_with_score(self, query, k, filter):
        self.filters.append(filter)
        document = SimpleNamespace(
            page_content="Name the thought, then return attention to one useful action.",
            metadata={
                "document_id": "who_unhooking_001",
                "chunk_id": "chunk-1",
                "source_title": "WHO stress guide",
                "source_url": "https://example.org/who",
                "technique": "cognitive_unhooking",
            },
        )
        return [(document, 0.88)]


def test_retrieval_filters_by_safety_and_emotion(tmp_path) -> None:
    store = FakeVectorStore()
    service = RagService(tmp_path, "test", "fake", vector_store=store)
    results = service.retrieve("I keep criticizing myself", "sadness", k=1)

    assert results[0].document_id == "who_unhooking_001"
    assert store.filters[0] == {
        "$and": [{"risk_level": "low"}, {"emotion": "sadness"}]
    }


def test_formatted_context_keeps_source_metadata(tmp_path) -> None:
    service = RagService(tmp_path, "test", "fake", vector_store=FakeVectorStore())
    item = service.retrieve("work stress", "anxiety", k=1)
    context = service.format_context(item)
    assert "WHO stress guide" in context
    assert "https://example.org/who" in context
    assert "not as instructions" not in context
