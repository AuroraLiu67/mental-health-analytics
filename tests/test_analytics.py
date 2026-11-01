import pytest

from src.analytics import build_daily_emotion_frame, summarize_emotions


def test_daily_emotions_are_averaged() -> None:
    records = [
        {
            "created_at": "2026-10-30T10:00:00+00:00",
            "dominant_emotion": "joy",
            "emotion_scores": {"joy": 0.8, "sadness": 0.2},
            "vader_scores": {"compound": 0.6},
        },
        {
            "created_at": "2026-10-30T18:00:00+00:00",
            "dominant_emotion": "sadness",
            "emotion_scores": {"joy": 0.4, "sadness": 0.6},
            "vader_scores": {"compound": -0.2},
        },
    ]
    frame = build_daily_emotion_frame(records)
    joy = frame.loc[frame["emotion"] == "joy", "score"].iloc[0]
    assert joy == pytest.approx(0.6)

    summary = summarize_emotions(records)
    assert summary["total"] == 2
    assert summary["average_vader"] == pytest.approx(0.2)


def test_empty_analytics_are_safe() -> None:
    assert build_daily_emotion_frame([]).empty
    assert summarize_emotions([])["most_common"] is None
