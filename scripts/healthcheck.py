from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.database import Database  # noqa: E402
from src.rag_service import RagService  # noqa: E402


def check(require_index: bool = False) -> tuple[dict, bool]:
    settings = Settings.from_env()
    result = {
        "database": False,
        "rag_index": False,
        "openai_configured": False,
        "app_version": settings.app_version,
    }
    try:
        database = Database(settings.database_path)
        database.initialize()
        with database.connect() as connection:
            connection.execute("SELECT 1").fetchone()
        result["database"] = True
    except Exception as exc:
        result["database_error"] = type(exc).__name__

    try:
        rag = RagService(
            settings.chroma_path,
            settings.chroma_collection,
            settings.embedding_model,
        )
        result["rag_index"] = rag.is_ready()
    except Exception as exc:
        result["rag_error"] = type(exc).__name__

    import os

    result["openai_configured"] = bool(os.getenv("OPENAI_API_KEY"))
    healthy = result["database"] and (result["rag_index"] or not require_index)
    result["status"] = "healthy" if healthy else "unhealthy"
    return result, healthy


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local MindHarbor dependencies")
    parser.add_argument("--require-index", action="store_true")
    args = parser.parse_args()
    result, healthy = check(require_index=args.require_index)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if healthy else 1)


if __name__ == "__main__":
    main()
