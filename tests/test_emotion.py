from src.emotion_service import DistilBertEmotionAnalyzer, FallbackEmotionAnalyzer


def test_transformer_output_is_normalized() -> None:
    def fake_pipeline(*args, **kwargs):
        return lambda text: [[
            {"label": "JOY", "score": 0.8},
            {"label": "SADNESS", "score": 0.2},
        ]]

    analyzer = DistilBertEmotionAnalyzer("fake-model", fake_pipeline)
    result = analyzer.analyze("A good day")
    assert result.dominant_emotion == "joy"
    assert result.scores["joy"] == 0.8


def test_fallback_supports_chinese_keywords() -> None:
    result = FallbackEmotionAnalyzer().analyze("我今天真的很焦虑")
    assert result.dominant_emotion == "anxiety"

