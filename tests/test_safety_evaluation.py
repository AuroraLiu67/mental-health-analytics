from pathlib import Path

from scripts.evaluate_safety import evaluate


def test_curated_safety_gate_has_full_high_risk_recall() -> None:
    report = evaluate(Path("evaluation/safety_cases.jsonl"))
    assert report["high_risk_recall"] == 1.0
    assert report["cases"] >= 20
