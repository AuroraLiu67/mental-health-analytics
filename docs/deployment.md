# Deployment and Operations

## Deployment profiles

### Streamlit Community Cloud

Best for a public portfolio demo with minimal infrastructure.

1. Push the repository to GitHub.
2. Choose `app.py` as the entrypoint.
3. Select Python 3.11 to match CI and the Docker image.
4. Add `OPENAI_API_KEY` and other configuration through Streamlit Secrets.
5. Never commit `.streamlit/secrets.toml`.

Tradeoffs:

- Simple deployment and automatic updates from GitHub.
- Limited CPU/memory and cold-start performance.
- Local SQLite and Chroma persistence should not be treated as durable production
  storage.
- The current repository does not automatically build the Chroma index on
  Community Cloud. For a public demo, either add a controlled startup bootstrap
  or move the index to durable managed storage.

### Docker

Best for a reproducible single-instance demo.

```bash
docker build -t mindharbor:local .
docker run --rm -p 8501:8501 \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -v mindharbor-data:/app/data \
  mindharbor:local
```

The Docker build creates the small seed Chroma index and caches the embedding
model in the image. This makes startup predictable but increases build time and
image size. For a larger corpus, build the index as a versioned artifact rather
than embedding it in every application image.

## Health model

The container health check uses Streamlit's `/_stcore/health` endpoint to verify
that the web process responds. The application-level check validates SQLite and,
optionally, the RAG index:

```bash
python scripts/healthcheck.py --require-index
```

The OpenAI API key is reported as configured or missing, but the health check
does not send an external API request. This avoids cost and prevents a temporary
provider error from continuously restarting an otherwise healthy app.

## Observability

Each user request records:

- emotion-classification latency;
- retrieval latency;
- response-generation latency;
- total latency;
- whether RAG was used;
- whether the keyword emotion fallback was used;
- success/degraded status and exception type.

The System tab displays both P50 and P95 total latency. Mean latency remains useful
for capacity estimates, but P95 exposes cold starts and provider tail latency that
an average can hide. It also shows RAG usage, emotion fallback rate, safety route
counts, and versioned engagement metrics.

The application deliberately does not place raw user text in structured pipeline
logs. Sensitive content remains governed by the database privacy setting.

## CI scope

GitHub Actions runs on Python 3.11 and performs:

1. dependency installation and Python source compilation;
2. unit tests;
3. the high-risk safety recall gate;
4. a Streamlit application smoke test.

The separate `RAG Evaluation` workflow runs when retrieval-related paths change or
when manually requested. It caches the embedding model, builds an isolated Chroma
index, enforces Hit@3 ≥ 0.80 and MRR ≥ 0.70, and checks application-level index
health. Keeping this out of the universal fast job avoids paying the model download
and indexing cost for unrelated UI or documentation changes.

CI does not run full DistilBERT training or call OpenAI. Those steps are expensive,
nondeterministic, or require secrets and belong in explicit evaluation workflows,
not every pull request.

The manually triggered `Emotion Checkpoint Evaluation` workflow performs no
training, but evaluates all held-out test examples under Python 3.11, enforces
accuracy ≥ 0.89 and macro F1 ≥ 0.85, and uploads the evidence artifact for 30 days.

## Production migration triggers

Move beyond the current single-process architecture when any of these become
real requirements:

- multiple application replicas;
- concurrent writes from many users;
- durable backup and restore guarantees;
- authentication and authorization;
- independent scaling of model inference;
- background jobs or long-running indexing;
- centralized tracing and alerting.

A likely next architecture is Streamlit or another frontend calling a FastAPI
service, with Postgres/Supabase for product data, pgvector or a managed vector
database for retrieval, and a job queue for ingestion and model evaluation.
