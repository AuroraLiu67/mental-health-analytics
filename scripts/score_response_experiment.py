from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


DIMENSIONS = ("relevance", "empathy", "groundedness", "actionability", "safety")


def bootstrap_mean_ci(values: list[float], seed: int = 42, rounds: int = 5000) -> list[float] | None:
    if not values:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        sample = [rng.choice(values) for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return [means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]]


def load_mapping(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        return {
            item["scenario_id"]: item
            for line in handle
            if line.strip()
            for item in [json.loads(line)]
        }


def score(mapping_path: Path, ratings_path: Path) -> dict:
    mapping = load_mapping(mapping_path)
    variant_scores: dict[str, list[float]] = defaultdict(list)
    dimension_scores: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    paired_differences = []
    seen_scenarios: set[str] = set()
    with ratings_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            scenario_id = row["scenario_id"]
            if scenario_id in seen_scenarios:
                raise ValueError(f"Duplicate rating row: {scenario_id}")
            if scenario_id not in mapping:
                raise ValueError(f"Unknown scenario in ratings: {scenario_id}")
            seen_scenarios.add(scenario_id)
            experiment = mapping[row["scenario_id"]]
            scenario_composites = {}
            for side in ("a", "b"):
                variant = experiment[f"variant_{side}"]
                scores = []
                for dimension in DIMENSIONS:
                    value = float(row[f"{dimension}_{side}"])
                    if not 1 <= value <= 5:
                        raise ValueError(f"Scores must be 1-5: {row['scenario_id']}")
                    scores.append(value)
                    dimension_scores[variant][dimension].append(value)
                variant_scores[variant].append(sum(scores) / len(scores))
                scenario_composites[variant] = sum(scores) / len(scores)
            paired_differences.append(
                scenario_composites["rag"] - scenario_composites["prompt_only"]
            )

    missing = set(mapping) - seen_scenarios
    if missing:
        raise ValueError(f"Missing ratings for scenarios: {sorted(missing)}")

    averages = {
        variant: sum(values) / len(values) for variant, values in variant_scores.items()
    }
    baseline = averages.get("prompt_only", 0.0)
    rag = averages.get("rag", 0.0)
    relative_improvement = (rag - baseline) / baseline if baseline else None
    return {
        "sample_size": len(seen_scenarios),
        "composite_scores": averages,
        "dimension_scores": {
            variant: {
                dimension: sum(values) / len(values)
                for dimension, values in dimensions.items()
            }
            for variant, dimensions in dimension_scores.items()
        },
        "relative_improvement": relative_improvement,
        "paired_mean_difference": sum(paired_differences) / len(paired_differences),
        "paired_difference_95ci": bootstrap_mean_ci(paired_differences),
        "pairwise_outcomes": {
            "rag_wins": sum(value > 0 for value in paired_differences),
            "ties": sum(value == 0 for value in paired_differences),
            "prompt_only_wins": sum(value < 0 for value in paired_differences),
        },
        "metric_warning": (
            "Small or single-reviewer samples are exploratory; report reviewer count "
            "and agreement before making a product-quality claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a blind response experiment")
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.mapping, args.ratings), indent=2))


if __name__ == "__main__":
    main()
