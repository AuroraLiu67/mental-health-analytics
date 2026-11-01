from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator


logger = logging.getLogger("mindharbor.pipeline")


@dataclass
class PipelineTrace:
    emotion_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    started_at: float = field(default_factory=time.perf_counter)
    status: str = "success"
    error_type: str | None = None

    @contextmanager
    def measure(self, field_name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            setattr(self, field_name, (time.perf_counter() - started) * 1000)

    @property
    def total_ms(self) -> float:
        return (time.perf_counter() - self.started_at) * 1000

    def fail(self, error: Exception) -> None:
        self.status = "degraded"
        self.error_type = type(error).__name__

    def log(self, **context) -> None:
        payload = {
            "event": "pipeline_complete",
            "status": self.status,
            "error_type": self.error_type,
            "emotion_ms": round(self.emotion_ms, 2),
            "retrieval_ms": round(self.retrieval_ms, 2),
            "generation_ms": round(self.generation_ms, 2),
            "total_ms": round(self.total_ms, 2),
            **context,
        }
        logger.info(json.dumps(payload, sort_keys=True))
