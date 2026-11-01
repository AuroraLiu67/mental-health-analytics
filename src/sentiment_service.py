from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SentimentResult:
    positive: float
    neutral: float
    negative: float
    compound: float

    def as_dict(self) -> dict[str, float]:
        return {
            "positive": self.positive,
            "neutral": self.neutral,
            "negative": self.negative,
            "compound": self.compound,
        }


class VaderSentimentAnalyzer:
    def __init__(self) -> None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        except ImportError as exc:
            raise RuntimeError(
                "vaderSentiment is not installed. Run: pip install vaderSentiment"
            ) from exc
        self._analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> SentimentResult:
        scores = self._analyzer.polarity_scores(text)
        return SentimentResult(
            positive=float(scores["pos"]),
            neutral=float(scores["neu"]),
            negative=float(scores["neg"]),
            compound=float(scores["compound"]),
        )

