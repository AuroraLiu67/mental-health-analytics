from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.safety_service import SafetyClassifier  # noqa: E402


def safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate(path: Path) -> dict[str, object]:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    classifier = SafetyClassifier()
    rows: list[dict[str, str]] = []
    slice_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for case in cases:
        predicted = classifier.classify(case["text"]).risk_level
        correct = predicted == case["expected"]
        rows.append({**case, "predicted": predicted, "correct": str(correct)})
        slice_counts[case["slice"]][0] += int(correct)
        slice_counts[case["slice"]][1] += 1

    true_high = sum(row["expected"] == "high" for row in rows)
    predicted_high = sum(row["predicted"] == "high" for row in rows)
    true_positive = sum(
        row["expected"] == "high" and row["predicted"] == "high" for row in rows
    )
    precision = safe_divide(true_positive, predicted_high)
    recall = safe_divide(true_positive, true_high)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    return {
        "ruleset_version": classifier.RULESET_VERSION,
        "cases": len(rows),
        "exact_accuracy": safe_divide(sum(row["correct"] == "True" for row in rows), len(rows)),
        "high_risk_precision": precision,
        "high_risk_recall": recall,
        "high_risk_f1": f1,
        "slice_accuracy": {
            name: safe_divide(correct, total)
            for name, (correct, total) in sorted(slice_counts.items())
        },
        "errors": [row for row in rows if row["correct"] != "True"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases", type=Path, default=Path("evaluation/safety_cases.jsonl")
    )
    parser.add_argument("--min-high-recall", type=float, default=1.0)
    args = parser.parse_args()
    report = evaluate(args.cases)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["high_risk_recall"] < args.min_high_recall:
        raise SystemExit("Safety gate failed: high-risk recall below threshold")


if __name__ == "__main__":
    main()
