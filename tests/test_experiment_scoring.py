import csv
import json

import pytest

from scripts.score_response_experiment import score


def test_blind_experiment_is_unblinded_and_scored(tmp_path) -> None:
    mapping = tmp_path / "mapping.jsonl"
    mapping.write_text(
        json.dumps(
            {
                "scenario_id": "s1",
                "variant_a": "rag",
                "variant_b": "prompt_only",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ratings = tmp_path / "ratings.csv"
    fields = ["scenario_id"] + [
        f"{dimension}_{side}"
        for side in ("a", "b")
        for dimension in (
            "relevance",
            "empathy",
            "groundedness",
            "actionability",
            "safety",
        )
    ]
    with ratings.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "scenario_id": "s1",
                **{field: 5 if field.endswith("_a") else 4 for field in fields[1:]},
            }
        )

    result = score(mapping, ratings)
    assert result["composite_scores"]["rag"] == 5
    assert result["composite_scores"]["prompt_only"] == 4
    assert result["relative_improvement"] == pytest.approx(0.25)
    assert result["paired_mean_difference"] == 1
    assert result["pairwise_outcomes"] == {
        "rag_wins": 1,
        "ties": 0,
        "prompt_only_wins": 0,
    }


def test_missing_rating_is_rejected(tmp_path) -> None:
    mapping = tmp_path / "mapping.jsonl"
    mapping.write_text(
        "\n".join(
            json.dumps({"scenario_id": item, "variant_a": "rag", "variant_b": "prompt_only"})
            for item in ("s1", "s2")
        )
        + "\n",
        encoding="utf-8",
    )
    ratings = tmp_path / "ratings.csv"
    fields = ["scenario_id"] + [
        f"{dimension}_{side}"
        for side in ("a", "b")
        for dimension in ("relevance", "empathy", "groundedness", "actionability", "safety")
    ]
    with ratings.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"scenario_id": "s1", **{field: 4 for field in fields[1:]}})
    with pytest.raises(ValueError, match="Missing ratings"):
        score(mapping, ratings)

