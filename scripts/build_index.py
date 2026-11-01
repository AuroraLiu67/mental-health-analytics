from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.embedding_service import SentenceTransformerEmbeddings  # noqa: E402


def load_seed_documents(path: Path) -> list[Document]:
    documents = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            required = {
                "document_id",
                "text",
                "source_title",
                "source_url",
                "technique",
                "emotion",
                "risk_level",
            }
            missing = required - item.keys()
            if missing:
                raise ValueError(f"Line {line_number} missing fields: {sorted(missing)}")
            metadata = {key: value for key, value in item.items() if key != "text"}
            documents.append(Document(page_content=item["text"], metadata=metadata))
    return documents


def chunk_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        raw_id = f"{chunk.metadata['document_id']}:{index}:{chunk.page_content}"
        chunk.metadata["chunk_id"] = hashlib.sha256(raw_id.encode()).hexdigest()[:16]
    return chunks


def build_index(source: Path, reset: bool = False) -> int:
    settings = Settings.from_env()
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    embeddings = SentenceTransformerEmbeddings(settings.embedding_model)

    if reset:
        import chromadb

        client = chromadb.PersistentClient(path=str(settings.chroma_path))
        try:
            client.delete_collection(settings.chroma_collection)
        except Exception:
            pass

    store = Chroma(
        collection_name=settings.chroma_collection,
        persist_directory=str(settings.chroma_path),
        embedding_function=embeddings,
    )
    chunks = chunk_documents(load_seed_documents(source))
    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    store.add_documents(chunks, ids=ids)
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the local Chroma index")
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "knowledge" / "processed" / "seed_knowledge.jsonl",
    )
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    count = build_index(args.source, reset=args.reset)
    print(f"Indexed {count} chunks")


if __name__ == "__main__":
    main()
