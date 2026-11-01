from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RetrievedKnowledge:
    document_id: str
    chunk_id: str
    text: str
    source_title: str
    source_url: str
    technique: str
    relevance_score: float | None

    def as_record(self) -> dict[str, Any]:
        return asdict(self)


class RagService:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str,
        embedding_model: str,
        vector_store: Any | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self._vector_store = vector_store

    def _store(self) -> Any:
        if self._vector_store is None:
            from langchain_chroma import Chroma

            from src.embedding_service import SentenceTransformerEmbeddings

            self._vector_store = Chroma(
                collection_name=self.collection_name,
                persist_directory=str(self.persist_directory),
                embedding_function=SentenceTransformerEmbeddings(self.embedding_model),
            )
        return self._vector_store

    def is_ready(self) -> bool:
        try:
            return self.persist_directory.exists() and self._store()._collection.count() > 0
        except Exception:
            return False

    def retrieve(
        self, user_text: str, emotion: str, k: int = 3
    ) -> list[RetrievedKnowledge]:
        query = f"User emotion: {emotion}. User situation: {user_text}"
        store = self._store()
        results = self._search(
            store,
            query,
            k,
            {"$and": [{"risk_level": "low"}, {"emotion": emotion}]},
        )
        if len(results) < k:
            fallback = self._search(store, query, k, {"risk_level": "low"})
            seen = {item.metadata.get("chunk_id") for item, _ in results}
            results.extend(
                (document, score)
                for document, score in fallback
                if document.metadata.get("chunk_id") not in seen
            )

        knowledge = []
        for document, distance in results[:k]:
            metadata = document.metadata
            relevance_score = 1.0 / (1.0 + max(0.0, float(distance)))
            knowledge.append(
                RetrievedKnowledge(
                    document_id=str(metadata.get("document_id", "unknown")),
                    chunk_id=str(metadata.get("chunk_id", "unknown")),
                    text=document.page_content,
                    source_title=str(metadata.get("source_title", "Unknown source")),
                    source_url=str(metadata.get("source_url", "")),
                    technique=str(metadata.get("technique", "general")),
                    relevance_score=relevance_score,
                )
            )
        return knowledge

    @staticmethod
    def _search(store: Any, query: str, k: int, metadata_filter: dict) -> list:
        return store.similarity_search_with_score(
            query,
            k=k,
            filter=metadata_filter,
        )

    @staticmethod
    def format_context(items: list[RetrievedKnowledge]) -> str:
        if not items:
            return ""
        blocks = []
        for index, item in enumerate(items, start=1):
            blocks.append(
                f"[Source {index}] {item.source_title}\n"
                f"URL: {item.source_url}\n"
                f"Technique: {item.technique}\n"
                f"Content: {item.text}"
            )
        return "\n\n".join(blocks)
