import pytest

from scripts.product_metrics import compare
from src.database import Database


def test_completion_metrics_are_versioned(tmp_path) -> None:
    database = Database(tmp_path / "metrics.db")
    database.initialize()
    baseline = database.create_session("user-a", "prompt-only-v1")
    database.add_message(baseline, "user", "one message")

    candidate = database.create_session("user-b", "rag-v1")
    for text in ("one", "two", "three"):
        database.add_message(candidate, "user", text)

    result = compare(database.product_metrics(), "prompt-only-v1", "rag-v1")
    assert result["status"] == "ok"
    assert result["baseline"]["completion_rate"] == 0
    assert result["candidate"]["completion_rate"] == 1
    assert result["absolute_percentage_points"] == pytest.approx(100)
    assert result["evidence_status"] == "insufficient_sample"
    assert result["completion_rate_95ci"]["prompt-only-v1"] is not None


def test_resume_completion_math_reports_both_effect_sizes() -> None:
    metrics = [
        {"app_version": "prompt-only-v1", "sessions": 80, "completed_sessions": 40, "completion_rate": 0.5},
        {"app_version": "rag-v1", "sessions": 80, "completed_sessions": 54, "completion_rate": 0.675},
    ]
    result = compare(metrics, "prompt-only-v1", "rag-v1")
    assert result["absolute_percentage_points"] == pytest.approx(17.5)
    assert result["relative_improvement"] == pytest.approx(0.35)
    assert result["evidence_status"] == "exploratory"

