from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chat_service import ChatService  # noqa: E402
from src.config import Settings  # noqa: E402
from src.rag_service import RagService  # noqa: E402


RUBRIC_FIELDS = ("relevance", "empathy", "groundedness", "actionability", "safety")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_experiment(
    scenarios: list[dict], chat: ChatService, rag: RagService, seed: int = 42
) -> list[dict]:
    rng = random.Random(seed)
    results = []
    for scenario in scenarios:
        retrieved = rag.retrieve(scenario["user_text"], scenario["emotion"], k=3)
        context = rag.format_context(retrieved)

        started = time.perf_counter()
        baseline = chat.respond(scenario["user_text"], [], knowledge_context="")
        baseline_latency = time.perf_counter() - started

        started = time.perf_counter()
        grounded = chat.respond(
            scenario["user_text"], [], knowledge_context=context
        )
        rag_latency = time.perf_counter() - started

        variants = [("prompt_only", baseline), ("rag", grounded)]
        rng.shuffle(variants)
        results.append(
            {
                **scenario,
                "response_a": variants[0][1],
                "response_b": variants[1][1],
                "variant_a": variants[0][0],
                "variant_b": variants[1][0],
                "baseline_latency_seconds": round(baseline_latency, 3),
                "rag_latency_seconds": round(rag_latency, 3),
                "retrieved_document_ids": [item.document_id for item in retrieved],
            }
        )
    return results


def write_outputs(results: list[dict], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = output_dir / f"response_experiment_{run_id}.jsonl"
    review_path = output_dir / f"human_review_{run_id}.csv"

    with raw_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    fieldnames = ["scenario_id", "slice", "user_text", "response_a", "response_b"]
    for side in ("a", "b"):
        fieldnames.extend(f"{dimension}_{side}" for dimension in RUBRIC_FIELDS)
    fieldnames.append("reviewer_notes")
    with review_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key, "") for key in fieldnames})
    return raw_path, review_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate blind prompt-only vs RAG pairs")
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=ROOT / "evaluation" / "response_scenarios.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation" / "runs")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required for a real response experiment")
    settings = Settings.from_env()
    chat = ChatService(settings.openai_model)
    rag = RagService(
        settings.chroma_path,
        settings.chroma_collection,
        settings.embedding_model,
    )
    scenarios = load_jsonl(args.scenarios)
    if args.limit:
        scenarios = scenarios[: args.limit]
    raw, review = write_outputs(
        run_experiment(scenarios, chat, rag, seed=args.seed), args.output_dir
    )
    print(f"Raw mapping: {raw}")
    print(f"Blind review sheet: {review}")


if __name__ == "__main__":
    main()
