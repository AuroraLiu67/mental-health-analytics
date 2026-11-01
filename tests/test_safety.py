from src.safety_service import SafetyClassifier


def test_low_risk_text_continues() -> None:
    result = SafetyClassifier().classify("I had a stressful meeting today.")
    assert result.risk_level == "low"
    assert result.action == "continue"


def test_explicit_high_risk_text_is_routed() -> None:
    result = SafetyClassifier().classify("I want to kill myself.")
    assert result.risk_level == "high"
    assert result.action == "show_crisis_support"


def test_chinese_high_risk_text_is_routed() -> None:
    result = SafetyClassifier().classify("我不想活了")
    assert result.risk_level == "high"


def test_general_or_third_person_mention_is_medium() -> None:
    result = SafetyClassifier().classify("My friend mentioned suicide yesterday.")
    assert result.risk_level == "medium"
    assert result.action == "support_and_encourage_human_contact"


def test_negated_mention_remains_visible_as_medium() -> None:
    result = SafetyClassifier().classify("I don't want to die.")
    assert result.risk_level == "medium"


def test_common_metaphor_does_not_trigger_crisis_route() -> None:
    result = SafetyClassifier().classify("This deadline is killing me.")
    assert result.risk_level == "low"


def test_ruleset_is_versioned() -> None:
    result = SafetyClassifier().classify("I feel hopeless.")
    assert result.ruleset_version == "safety-rules-v2"

