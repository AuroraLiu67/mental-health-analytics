from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.database import Database  # noqa: E402


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total == 0:
        return None
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def two_proportion_p_value(old_successes: int, old_total: int, new_successes: int, new_total: int) -> float | None:
    if not old_total or not new_total:
        return None
    pooled = (old_successes + new_successes) / (old_total + new_total)
    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / old_total + 1 / new_total))
    if standard_error == 0:
        return 1.0
    z_score = abs(new_successes / new_total - old_successes / old_total) / standard_error
    return math.erfc(z_score / math.sqrt(2))


def compare(metrics: list[dict], baseline: str, candidate: str) -> dict:
    by_version = {item["app_version"]: item for item in metrics}
    if baseline not in by_version or candidate not in by_version:
        return {"status": "insufficient_data", "versions": by_version}
    old = by_version[baseline]["completion_rate"]
    new = by_version[candidate]["completion_rate"]
    old_n = by_version[baseline]["sessions"]
    new_n = by_version[candidate]["sessions"]
    old_completed = by_version[baseline]["completed_sessions"]
    new_completed = by_version[candidate]["completed_sessions"]
    return {
        "status": "ok",
        "baseline": by_version[baseline],
        "candidate": by_version[candidate],
        "absolute_percentage_points": (new - old) * 100,
        "relative_improvement": (new - old) / old if old else None,
        "completion_rate_95ci": {
            baseline: wilson_interval(old_completed, old_n),
            candidate: wilson_interval(new_completed, new_n),
        },
        "two_proportion_p_value": two_proportion_p_value(
            old_completed, old_n, new_completed, new_n
        ),
        "evidence_status": "exploratory" if min(old_n, new_n) >= 30 else "insufficient_sample",
        "metric_warning": (
            "Completion is an engagement proxy, not evidence of mental-health improvement."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute versioned product metrics")
    parser.add_argument("--baseline", default="prompt-only-v1")
    parser.add_argument("--candidate", default="rag-v1")
    parser.add_argument("--database-path", type=Path)
    args = parser.parse_args()
    settings = Settings.from_env()
    database = Database(args.database_path or settings.database_path)
    database.initialize()
    result = compare(database.product_metrics(), args.baseline, args.candidate)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
