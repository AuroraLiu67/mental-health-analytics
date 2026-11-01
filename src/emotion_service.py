from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class EmotionResult:
    dominant_emotion: str
    scores: dict[str, float]
    model_version: str


class DistilBertEmotionAnalyzer:
    """Lazy-loading Hugging Face emotion classifier.

    The default model is English-first. Keeping the model behind this interface
    allows a future Chinese or multilingual fine-tuned checkpoint to be swapped
    in without changing the rest of the application.
    """

    def __init__(
        self,
        model_name: str,
        pipeline_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self._pipeline_factory = pipeline_factory
        self._classifier: Any | None = None

    def _load(self) -> Any:
        if self._classifier is None:
            if self._pipeline_factory is None:
                try:
                    from transformers import pipeline
                except ImportError as exc:
                    raise RuntimeError(
                        "transformers is not installed. Run: pip install transformers torch"
                    ) from exc
                self._pipeline_factory = pipeline
            self._classifier = self._pipeline_factory(
                "text-classification",
                model=self.model_name,
                top_k=None,
            )
        return self._classifier

    def analyze(self, text: str) -> EmotionResult:
        raw = self._load()(text)
        predictions = raw[0] if raw and isinstance(raw[0], list) else raw
        scores = {
            str(item["label"]).lower(): round(float(item["score"]), 4)
            for item in predictions
        }
        if not scores:
            return EmotionResult("neutral", {"neutral": 1.0}, self.model_name)
        dominant = max(scores, key=scores.get)
        return EmotionResult(dominant, scores, self.model_name)


class FallbackEmotionAnalyzer:
    """Deterministic fallback used when the transformer cannot be loaded."""

    def analyze(self, text: str) -> EmotionResult:
        lowered = text.lower()
        lexicon = {
            "sadness": ("sad", "down", "upset", "难过", "伤心", "低落"),
            "anger": ("angry", "mad", "furious", "生气", "愤怒"),
            "fear": ("afraid", "scared", "fear", "害怕", "恐惧"),
            "joy": ("happy", "glad", "excited", "开心", "高兴"),
            "anxiety": ("anxious", "worried", "nervous", "焦虑", "担心"),
        }
        hits = {
            emotion: float(any(term in lowered for term in terms))
            for emotion, terms in lexicon.items()
        }
        dominant = max(hits, key=hits.get)
        if hits[dominant] == 0:
            dominant = "neutral"
            hits["neutral"] = 1.0
        return EmotionResult(dominant, hits, "keyword-fallback-v1")

