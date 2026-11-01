from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.rag_service import RagService  # noqa: E402


def load_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(cases: list[dict], service: RagService, k: int = 3) -> dict:
    hits = 0
    reciprocal_ranks = []
    details = []
    for case in cases:
        retrieved = service.retrieve(case["query"], case["emotion"], k=k)
        ids = [item.document_id for item in retrieved]
        expected = set(case["expected_document_ids"])
        matching_ranks = [index + 1 for index, doc_id in enumerate(ids) if doc_id in expected]
        hit = bool(matching_ranks)
        hits += int(hit)
        reciprocal_ranks.append(1.0 / min(matching_ranks) if hit else 0.0)
        details.append(
            {
                "case_id": case["case_id"],
                "hit": hit,
                "retrieved": ids,
                "expected": sorted(expected),
            }
        )
    count = len(cases)
    return {
        "cases": count,
        f"hit_at_{k}": hits / count if count else 0.0,
        "mrr": sum(reciprocal_ranks) / count if count else 0.0,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local RAG retrieval")
    parser.add_argument(
        "--cases",
        type=Path,
        default=ROOT / "evaluation" / "retrieval_cases.jsonl",
    )
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    settings = Settings.from_env()
    service = RagService(
        settings.chroma_path,
        settings.chroma_collection,
        settings.embedding_model,
    )
    result = evaluate(load_cases(args.cases), service, k=args.k)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
