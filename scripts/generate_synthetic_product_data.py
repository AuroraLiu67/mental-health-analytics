from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.database import Database  # noqa: E402


def seed_version(
    database: Database,
    version: str,
    sessions: int,
    completed_sessions: int,
) -> None:
    for index in range(sessions):
        session_id = database.create_session(f"synthetic-{version}-{index:03d}", version)
        message_count = 3 if index < completed_sessions else 1
        for message_index in range(message_count):
            database.add_message(
                session_id,
                "user",
                f"[SYNTHETIC] {version} session {index} message {message_index}",
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an isolated synthetic database for metric-pipeline demos"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evaluation" / "runs" / "synthetic_product_metrics.db",
    )
    parser.add_argument("--sessions-per-version", type=int, default=80)
    parser.add_argument("--baseline-completed", type=int, default=40)
    parser.add_argument("--candidate-completed", type=int, default=54)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.baseline_completed <= args.sessions_per_version:
        raise SystemExit("baseline-completed must be between 0 and sessions-per-version")
    if not 0 <= args.candidate_completed <= args.sessions_per_version:
        raise SystemExit("candidate-completed must be between 0 and sessions-per-version")
    if args.output.exists() and not args.force:
        raise SystemExit(f"Refusing to overwrite {args.output}; pass --force")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    database = Database(args.output)
    database.initialize()
    seed_version(
        database, "prompt-only-v1", args.sessions_per_version, args.baseline_completed
    )
    seed_version(database, "rag-v1", args.sessions_per_version, args.candidate_completed)

    manifest = {
        "data_classification": "synthetic_demo_only",
        "database": str(args.output),
        "completion_definition": "at least 3 user messages or at least 1 feedback event",
        "versions": {
            "prompt-only-v1": {
                "sessions": args.sessions_per_version,
                "completed": args.baseline_completed,
            },
            "rag-v1": {
                "sessions": args.sessions_per_version,
                "completed": args.candidate_completed,
            },
        },
        "warning": "Designed fixture; must not be reported as observed user behavior.",
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
