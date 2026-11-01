from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

matplotlib_cache = Path(tempfile.gettempdir()) / "mindharbor-matplotlib"
matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))

import matplotlib.pyplot as plt
import streamlit as st

from src.analytics import build_daily_emotion_frame, summarize_emotions
from src.chat_service import ChatService
from src.config import Settings
from src.database import Database
from src.emotion_service import DistilBertEmotionAnalyzer, FallbackEmotionAnalyzer
from src.observability import PipelineTrace
from src.rag_service import RagService
from src.safety_service import (
    SafetyClassifier,
    crisis_support_message,
    medium_support_message,
)
from src.sentiment_service import VaderSentimentAnalyzer


settings = Settings.from_env()
st.set_page_config(page_title=settings.app_name, page_icon="🌿", layout="wide")


@st.cache_resource
def get_database() -> Database:
    database = Database(settings.database_path)
    database.initialize()
    return database


@st.cache_resource
def get_sentiment_analyzer() -> VaderSentimentAnalyzer:
    return VaderSentimentAnalyzer()


@st.cache_resource
def get_emotion_analyzer() -> DistilBertEmotionAnalyzer:
    return DistilBertEmotionAnalyzer(settings.emotion_model)


@st.cache_resource
def get_rag_service() -> RagService:
    return RagService(
        persist_directory=settings.chroma_path,
        collection_name=settings.chroma_collection,
        embedding_model=settings.embedding_model,
    )


def initialize_session(database: Database) -> None:
    if "anonymous_user_id" not in st.session_state:
        st.session_state.anonymous_user_id = str(uuid.uuid4())
    if "session_id" not in st.session_state:
        st.session_state.session_id = database.create_session(
            st.session_state.anonymous_user_id,
            settings.app_version,
        )
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rated_messages" not in st.session_state:
        st.session_state.rated_messages = set()


def save_rating(database: Database, message_id: int, rating: int) -> None:
    if message_id in st.session_state.rated_messages:
        return
    database.add_feedback(message_id, explicit_rating=rating)
    st.session_state.rated_messages.add(message_id)
    st.toast("Thanks—your feedback was saved.")


def render_message(database: Database, message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("emotion"):
            st.caption(f"Detected emotion: {message['emotion']}")
        if message.get("sources"):
            with st.expander("Sources used"):
                for source in message["sources"]:
                    st.markdown(f"- [{source['source_title']}]({source['source_url']})")
        message_id = message.get("message_id")
        if message["role"] == "assistant" and message_id:
            if message_id in st.session_state.rated_messages:
                st.caption("Feedback recorded ✓")
            else:
                helpful, not_helpful, _ = st.columns([1, 1, 6])
                with helpful:
                    st.button(
                        "👍 Helpful",
                        key=f"helpful-{message_id}",
                        on_click=save_rating,
                        args=(database, message_id, 1),
                    )
                with not_helpful:
                    st.button(
                        "👎 Not helpful",
                        key=f"not-helpful-{message_id}",
                        on_click=save_rating,
                        args=(database, message_id, -1),
                    )


database = get_database()
chat_service = ChatService(settings.openai_model)
safety_classifier = SafetyClassifier()
rag_service = get_rag_service()
initialize_session(database)

st.title("🌿 MindHarbor")
st.caption("A non-diagnostic emotional support and reflection demo")
st.info(
    "This application is for reflection and educational support only. "
    "It does not provide diagnosis, treatment, or emergency services."
)

with st.sidebar:
    st.subheader("Session")
    st.write(f"Session ID: `{st.session_state.session_id}`")
    st.write(f"App version: `{settings.app_version}`")
    st.write(f"Model: `{settings.openai_model}`")
    if chat_service.is_configured:
        st.success("OpenAI API configured")
    else:
        st.warning("Demo response mode")
    if rag_service.is_ready():
        st.success("Local RAG index ready")
    else:
        st.warning("RAG index not built")
    st.divider()
    st.caption(
        "The default DistilBERT checkpoint is English-first. "
        "A multilingual checkpoint can be configured through EMOTION_MODEL."
    )

chat_tab, dashboard_tab, data_tab, system_tab = st.tabs(
    ["💬 Talk", "📈 Emotion trends", "🔒 Data & privacy", "🛠 System"]
)

with chat_tab:
    for message in st.session_state.messages:
        render_message(database, message)

    user_text = st.chat_input("What has been on your mind?")
    if user_text:
        trace = PipelineTrace()
        user_message_id = database.add_message(
            st.session_state.session_id,
            "user",
            user_text if settings.save_message_content else None,
        )
        safety = safety_classifier.classify(user_text)
        with trace.measure("emotion_ms"):
            sentiment = get_sentiment_analyzer().analyze(user_text)
            try:
                emotion = get_emotion_analyzer().analyze(user_text)
            except Exception as exc:
                trace.fail(exc)
                emotion = FallbackEmotionAnalyzer().analyze(user_text)

        database.add_emotion_record(
            user_message_id,
            sentiment.as_dict(),
            emotion.dominant_emotion,
            emotion.scores,
            emotion.model_version,
        )
        database.add_safety_event(
            user_message_id,
            safety.risk_level,
            safety.matched_signals,
            safety.action,
        )
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_text,
                "emotion": emotion.dominant_emotion,
                "message_id": user_message_id,
            }
        )

        retrieved = []
        if safety.risk_level in {"low", "medium"} and rag_service.is_ready():
            with trace.measure("retrieval_ms"):
                try:
                    retrieved = rag_service.retrieve(
                        user_text, emotion.dominant_emotion, k=3
                    )
                    database.add_retrieval_records(
                        user_message_id, [item.as_record() for item in retrieved]
                    )
                except Exception as exc:
                    trace.fail(exc)
                    st.warning(f"Knowledge retrieval unavailable: {type(exc).__name__}")

        if safety.risk_level == "high":
            reply = crisis_support_message()
        else:
            with trace.measure("generation_ms"):
                try:
                    history = [
                        {"role": item["role"], "content": item["content"]}
                        for item in st.session_state.messages[:-1]
                    ]
                    reply = chat_service.respond(
                        user_text,
                        history,
                        knowledge_context=rag_service.format_context(retrieved),
                    )
                except Exception as exc:
                    trace.fail(exc)
                    reply = (
                        "I’m sorry—the response service is temporarily unavailable. "
                        "Please try again shortly. Your message was still recorded locally."
                    )
                    st.error(f"Response generation failed: {type(exc).__name__}")

            if safety.risk_level == "medium":
                reply = f"{medium_support_message()}\n\n{reply}"

        assistant_message_id = database.add_message(
            st.session_state.session_id,
            "assistant",
            reply if settings.save_message_content else None,
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": reply,
                "message_id": assistant_message_id,
                "sources": [item.as_record() for item in retrieved],
            }
        )
        fallback_used = emotion.model_version == "keyword-fallback-v1"
        database.add_pipeline_run(
            session_id=st.session_state.session_id,
            user_message_id=user_message_id,
            app_version=settings.app_version,
            status=trace.status,
            emotion_ms=trace.emotion_ms,
            retrieval_ms=trace.retrieval_ms,
            generation_ms=trace.generation_ms,
            total_ms=trace.total_ms,
            rag_used=bool(retrieved),
            fallback_used=fallback_used,
            error_type=trace.error_type,
        )
        trace.log(
            app_version=settings.app_version,
            risk_level=safety.risk_level,
            rag_used=bool(retrieved),
            fallback_used=fallback_used,
        )
        st.rerun()

with dashboard_tab:
    period = st.segmented_control(
        "Time range",
        options=[7, 30],
        default=7,
        format_func=lambda value: f"{value} days",
    )
    records = database.list_emotion_records(
        st.session_state.anonymous_user_id, days=int(period or 7)
    )
    summary = summarize_emotions(records)

    total_col, emotion_col, vader_col = st.columns(3)
    total_col.metric("Analyzed messages", summary["total"])
    emotion_col.metric("Most common emotion", summary["most_common"] or "—")
    vader_col.metric("Average VADER compound", f"{summary['average_vader']:.2f}")

    daily = build_daily_emotion_frame(records)
    if daily.empty:
        st.info("No emotion data yet. Send a message in the Talk tab to begin.")
    else:
        pivot = daily.pivot(index="date", columns="emotion", values="score").fillna(0)
        figure, axis = plt.subplots(figsize=(10, 4.5))
        for emotion_name in pivot.columns:
            axis.plot(
                pivot.index,
                pivot[emotion_name],
                marker="o",
                linewidth=2,
                label=emotion_name,
            )
        axis.set_title(f"Average daily emotion scores — last {int(period or 7)} days")
        axis.set_xlabel("Date")
        axis.set_ylabel("Model score")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.2)
        axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
        figure.autofmt_xdate()
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
        st.caption(
            "These scores summarize patterns in text and are not clinical measures "
            "of mental-health improvement or deterioration."
        )

with data_tab:
    st.subheader("Export your data")
    st.write(
        "Download this anonymous profile’s messages, emotion scores, safety routing, "
        "and feedback as a CSV file."
    )
    csv_data = database.export_user_csv(st.session_state.anonymous_user_id)
    st.download_button(
        "Download CSV",
        data=csv_data,
        file_name="mindharbor_data.csv",
        mime="text/csv",
        width="stretch",
    )

    st.divider()
    st.subheader("Storage settings")
    if settings.save_message_content:
        st.warning(
            "Raw message storage is enabled. Set SAVE_MESSAGE_CONTENT=false before "
            "starting the app to keep only derived emotion and safety records."
        )
    else:
        st.success("Privacy mode is active: raw message content is not stored.")

    st.divider()
    st.subheader("Delete this anonymous profile")
    confirmed = st.checkbox("I understand this permanently deletes the local records.")
    if st.button(
        "Delete my local data",
        type="primary",
        disabled=not confirmed,
        width="stretch",
    ):
        database.delete_user_data(st.session_state.anonymous_user_id)
        for key in ("anonymous_user_id", "session_id", "messages", "rated_messages"):
            st.session_state.pop(key, None)
        st.rerun()

with system_tab:
    st.subheader("Local pipeline observability")
    pipeline = database.pipeline_metrics(settings.app_version)
    run_col, success_col, latency_col, tail_col = st.columns(4)
    run_col.metric("Runs", int(pipeline["runs"]))
    success_col.metric("Success rate", f"{pipeline['success_rate'] * 100:.1f}%")
    latency_col.metric("P50 total latency", f"{pipeline['p50_total_ms']:.0f} ms")
    tail_col.metric("P95 total latency", f"{pipeline['p95_total_ms']:.0f} ms")

    rag_col, fallback_col, version_col = st.columns(3)
    rag_col.metric("RAG usage", f"{pipeline['rag_usage_rate'] * 100:.1f}%")
    fallback_col.metric("Emotion fallback", f"{pipeline['fallback_rate'] * 100:.1f}%")
    version_col.metric("App version", settings.app_version)
    st.dataframe(
        {
            "Stage": ["Emotion", "Retrieval", "Generation"],
            "Average latency (ms)": [
                pipeline["average_emotion_ms"],
                pipeline["average_retrieval_ms"],
                pipeline["average_generation_ms"],
            ],
        },
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Metrics are local aggregates for the current app version. They support "
        "debugging and capacity planning; they are not user wellbeing metrics."
    )

    st.divider()
    safety_col, product_col = st.columns(2)
    with safety_col:
        st.subheader("Safety routing distribution")
        safety_routes = database.safety_route_metrics()
        if safety_routes:
            st.dataframe(safety_routes, width="stretch", hide_index=True)
        else:
            st.info("No safety events recorded yet.")
        st.caption(
            "Route counts support regression monitoring. They do not estimate "
            "clinical risk prevalence."
        )
    with product_col:
        st.subheader("Versioned engagement metrics")
        product_rows = database.product_metrics()
        if product_rows:
            st.dataframe(product_rows, width="stretch", hide_index=True)
        else:
            st.info("No sessions recorded yet.")
        st.caption(
            "Completion means ≥3 user messages or explicit feedback; it is not a "
            "mental-health outcome."
        )
