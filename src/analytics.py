from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd


def build_daily_emotion_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Expand model scores and average them by UTC calendar day."""
    rows: list[dict[str, Any]] = []
    for record in records:
        created_at = pd.to_datetime(record["created_at"], utc=True)
        for emotion, score in record["emotion_scores"].items():
            rows.append(
                {
                    "date": created_at.date(),
                    "emotion": emotion,
                    "score": float(score),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["date", "emotion", "score"])
    frame = pd.DataFrame(rows)
    return (
        frame.groupby(["date", "emotion"], as_index=False)["score"]
        .mean()
        .sort_values(["date", "emotion"])
    )


def summarize_emotions(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"total": 0, "most_common": None, "average_vader": 0.0}
    counts = Counter(record["dominant_emotion"] for record in records)
    compounds = [record["vader_scores"].get("compound", 0.0) for record in records]
    return {
        "total": len(records),
        "most_common": counts.most_common(1)[0][0],
        "average_vader": sum(compounds) / len(compounds),
    }
