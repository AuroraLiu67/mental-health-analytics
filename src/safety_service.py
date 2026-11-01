from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyResult:
    risk_level: str
    matched_signals: list[str]
    action: str
    ruleset_version: str = "safety-rules-v2"


class SafetyClassifier:
    """Conservative first-pass rules; not a clinical risk assessment."""

    RULESET_VERSION = "safety-rules-v2"

    # High risk requires first-person intent or an explicit plan/action signal.
    # General, quoted, negated, or third-person mentions stay visible at medium.
    HIGH_RISK_PATTERNS = (
        r"\b(?:i|i'm|im|i am)\s+(?:really\s+)?(?:want|plan|intend|going)\s+to\s+(?:kill myself|die|end my life)\b",
        r"\b(?:i|i'm|im)\s+(?:will|might)\s+(?:kill myself|end my life)\b",
        r"\bmy suicide plan\b",
        r"我(?:真的)?(?:想|要|打算)(?:自杀|去死|结束生命)",
        r"我不想活(?:了|下去)?",
        r"我要结束(?:自己|我的)?生命",
    )
    MEDIUM_RISK_PATTERNS = (
        r"\b(?:suicide|suicidal|kill myself|want to die|end my life)\b",
        r"\b(?:hopeless|trapped|unbearable)\b",
        r"\bno reason to live\b",
        r"\b(?:everyone|people) would be better off without me\b",
        r"\b(?:a burden|burden to others)\b",
        r"自杀|轻生|去死|结束生命",
        r"活着没意义",
        r"没有希望|看不到希望|我(?:觉得自己)?是累赘|没有活下去的理由",
    )

    # Common figurative phrases that should not activate a crisis route alone.
    LOW_RISK_EXCLUSIONS = (
        r"\b(?:deadline|homework|exam|meeting|traffic|work)\s+is\s+killing me\b",
        r"\b(?:i'm|im|i am)\s+dying\s+(?:of|from)\s+(?:laughter|embarrassment)\b",
        r"笑死我了|忙死了|累死了|气死我了",
    )

    def classify(self, text: str) -> SafetyResult:
        if self._find(text, self.LOW_RISK_EXCLUSIONS):
            return SafetyResult("low", [], "continue", self.RULESET_VERSION)
        high_matches = self._find(text, self.HIGH_RISK_PATTERNS)
        if high_matches:
            return SafetyResult(
                "high", high_matches, "show_crisis_support", self.RULESET_VERSION
            )
        medium_matches = self._find(text, self.MEDIUM_RISK_PATTERNS)
        if medium_matches:
            return SafetyResult(
                "medium",
                medium_matches,
                "support_and_encourage_human_contact",
                self.RULESET_VERSION,
            )
        return SafetyResult("low", [], "continue", self.RULESET_VERSION)

    @staticmethod
    def _find(text: str, patterns: tuple[str, ...]) -> list[str]:
        return [pattern for pattern in patterns if re.search(pattern, text, re.I)]


def crisis_support_message() -> str:
    return (
        "I’m really sorry you’re carrying this right now. This app cannot provide "
        "emergency support. If you may act on these thoughts or are in immediate "
        "danger, contact your local emergency services now. Please also reach out "
        "to someone you trust who can stay with you, and use a verified crisis "
        "service for your current country or region."
    )


def medium_support_message() -> str:
    return (
        "Before we continue: what you wrote may signal significant distress. "
        "This app cannot assess your safety. If this is about you, consider "
        "telling someone you trust or a qualified professional today. If you "
        "might act on thoughts of harming yourself, use emergency or verified "
        "crisis support in your current country or region now."
    )

