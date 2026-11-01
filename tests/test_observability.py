import time

from src.database import Database
from src.observability import PipelineTrace


def test_trace_measures_steps_and_failure() -> None:
    trace = PipelineTrace()
    with trace.measure("retrieval_ms"):
        time.sleep(0.001)
    trace.fail(ValueError("test"))
    assert trace.retrieval_ms > 0
    assert trace.status == "degraded"
    assert trace.error_type == "ValueError"


def test_pipeline_metrics_are_aggregated(tmp_path) -> None:
    database = Database(tmp_path / "pipeline.db")
    database.initialize()
    session_id = database.create_session("user", "rag-v1")
    message_id = database.add_message(session_id, "user", "hello")
    database.add_pipeline_run(
        session_id,
        message_id,
        "rag-v1",
        "success",
        emotion_ms=20,
        retrieval_ms=30,
        generation_ms=100,
        total_ms=160,
        rag_used=True,
        fallback_used=False,
    )
    result = database.pipeline_metrics("rag-v1")
    assert result["runs"] == 1
    assert result["average_total_ms"] == 160
    assert result["rag_usage_rate"] == 1
    assert result["success_rate"] == 1
    assert result["p50_total_ms"] == 160
    assert result["p95_total_ms"] == 160


def test_pipeline_metrics_include_tail_latency(tmp_path) -> None:
    database = Database(tmp_path / "latency.db")
    database.initialize()
    session_id = database.create_session("user", "rag-v1")
    for index, latency in enumerate((100, 200, 300)):
        message_id = database.add_message(session_id, "user", str(index))
        database.add_pipeline_run(
            session_id,
            message_id,
            "rag-v1",
            "success",
            emotion_ms=10,
            retrieval_ms=20,
            generation_ms=50,
            total_ms=latency,
            rag_used=True,
            fallback_used=False,
        )
    result = database.pipeline_metrics("rag-v1")
    assert result["p50_total_ms"] == 200
    assert result["p95_total_ms"] == 290

