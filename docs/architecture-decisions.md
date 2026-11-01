# Architecture Decisions and Interview Narrative

This file records decisions that are easy to lose when a prototype grows. The
goal is not to claim that every choice is optimal; it is to make each tradeoff
explicit, testable, and reversible.

## ADR-001 — Modular NLP pipeline instead of one GPT prompt

**Decision:** Separate VADER sentiment, DistilBERT emotion classification,
retrieval, generation, persistence, and safety routing.

**Why:** Each component can be evaluated independently. The 89% classifier
accuracy belongs to DistilBERT, retrieval metrics belong to Chroma, and response
quality belongs to the RAG-versus-prompt-only experiment.

**Tradeoff:** More interfaces and failure modes than a single API call. The app
must define fallbacks when the model, index, or API is unavailable.

**Interview story:** A monolithic prompt was fast to prototype but impossible to
debug. The team could not tell whether a poor answer came from emotion detection,
missing evidence, or generation. Decomposition made errors observable.

## ADR-002 — Local Sentence Transformers embeddings

**Decision:** Use `all-MiniLM-L6-v2` locally for the MVP.

**Benefits:** No per-query embedding cost, no raw knowledge text sent to another
embedding service, and the index can work offline after the first download.

**Costs:** First-run download and model-loading latency, larger deployment image,
and weaker multilingual behavior than a carefully selected multilingual model.

**Operational fix:** Store the Hugging Face cache under `data/model_cache/`
instead of assuming that the runtime can write to the user's home directory.

**Future option:** Replace the adapter with OpenAI embeddings for managed
inference, or a multilingual Sentence Transformer for Chinese support. The rest
of the RAG service does not change because it depends on LangChain's embedding
interface.

## ADR-003 — ChromaDB rather than a managed vector database

**Decision:** Persist Chroma locally for Phase 2.

**Benefits:** Minimal infrastructure, metadata filtering, reproducible local
development, and a credible fit for a 1,200-document student-project corpus.

**Costs:** Limited concurrent writes, no built-in multi-region availability, and
filesystem persistence that does not naturally scale to many application
instances.

**Migration trigger:** Move to a managed vector service or Postgres/pgvector when
concurrent users, multi-instance deployment, or operational backups become real
requirements.

## ADR-004 — Filter by safety and emotion, then fall back

**Decision:** First retrieve documents with `risk_level=low` and an exact emotion
metadata match. If fewer than `k` results are available, search all low-risk
documents and deduplicate results.

**Benefits:** More predictable suggestions and a hard separation between ordinary
self-help material and crisis handling.

**Costs:** Emotion classification errors can hide relevant cross-emotion
documents. The fallback improves recall at the cost of occasionally returning a
less tailored exercise.

**Evaluation:** Track Hit@3 and MRR on a fixed retrieval set, then separately
evaluate grounded response quality. Retrieval success does not prove response
quality.

## ADR-005 — Curated seed corpus before 1,200+ items

**Decision:** Begin with ten traceable documents and synthetic scenarios.

**Benefits:** Source metadata, safety labeling, and retrieval behavior can be
tested before scaling ingestion.

**Costs:** Coverage is intentionally narrow. The app must not claim the resume's
1,200+ corpus until the ingestion manifest actually contains that many reviewed
items.

**Scale path:** Add an ingestion manifest, content hashes, license fields, review
status, and dataset version. Rebuild the index deterministically and report the
actual indexed document/chunk counts.

## ADR-006 — Synchronous Streamlit orchestration

**Decision:** Keep inference and retrieval in the Streamlit process for the MVP.

**Benefits:** One deployable service and fast iteration for user interviews.

**Costs:** Cold starts block a request, long work cannot be queued, and horizontal
scaling is limited.

**Migration trigger:** Split model/RAG operations into a FastAPI service with a
job queue when latency, concurrency, or independent scaling becomes measurable.

## ADR-007 — Store retrieval provenance in SQLite

**Decision:** Record every retrieved chunk, distance-derived display score, and
source URL alongside the triggering user message.

**Benefits:** Enables error analysis, groundedness review, and reproduction of the
30% response-quality experiment.

**Caveat:** The displayed relevance value is derived from vector distance using
`1 / (1 + distance)`. It is useful for ordering and diagnostics but is not a
calibrated probability.

## Resume metric contract

- **89% accuracy:** must refer to a named DistilBERT experiment on a held-out test
  set, with dataset version and macro F1 reported alongside it.
- **1,200+ texts:** must be counted from a versioned ingestion manifest, not from
  generated chunks or duplicated documents.
- **~30% response-quality improvement:** must compare prompt-only and RAG answers
  on the same scenario set with a predefined rubric.
- **50% to 67.5% completion:** must use a stable completion definition and be
  described as +17.5 percentage points or 35% relative improvement.

## ADR-008 — Separate synthetic pipeline checks from product evidence

**Decision:** Synthetic sessions live in an isolated SQLite database with a
`synthetic_demo_only` manifest and `[SYNTHETIC]` message prefix. The production
metrics database is never populated by the generator.

**Why:** A deterministic fixture is useful for verifying SQL aggregation, version
segmentation, confidence intervals, and the resume's effect-size arithmetic. It is
not evidence that users behaved differently.

**Tradeoff:** The fixture makes the demo reproducible but cannot validate the
assumptions behind completion, selection bias, novelty effects, or causal impact.

**Release rule:** Resume and interview claims may use observed numbers only when the
saved dataset has consent/provenance, an assignment policy, sample sizes, version
definitions, exclusions, and a frozen analysis output.
