from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_CACHE = ROOT_DIR / "data" / "model_cache"
DEFAULT_MODEL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(DEFAULT_MODEL_CACHE))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(DEFAULT_MODEL_CACHE))


@dataclass(frozen=True)
class Settings:
    app_name: str = "MindHarbor"
    app_version: str = "rag-v1"
    database_path: Path = ROOT_DIR / "data" / "app.db"
    openai_model: str = "gpt-4o-mini"
    emotion_model: str = "bhadresh-savani/distilbert-base-uncased-emotion"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_path: Path = ROOT_DIR / "data" / "chroma"
    chroma_collection: str = "mental_health_seed_v1"
    save_message_content: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_name=os.getenv("APP_NAME", "MindHarbor"),
            app_version=os.getenv("APP_VERSION", "rag-v1"),
            database_path=Path(
                os.getenv("DATABASE_PATH", str(ROOT_DIR / "data" / "app.db"))
            ),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            emotion_model=os.getenv(
                "EMOTION_MODEL",
                "bhadresh-savani/distilbert-base-uncased-emotion",
            ),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            chroma_path=Path(
                os.getenv("CHROMA_PATH", str(ROOT_DIR / "data" / "chroma"))
            ),
            chroma_collection=os.getenv(
                "CHROMA_COLLECTION", "mental_health_seed_v1"
            ),
            save_message_content=os.getenv("SAVE_MESSAGE_CONTENT", "true").lower()
            in {"1", "true", "yes"},
        )

