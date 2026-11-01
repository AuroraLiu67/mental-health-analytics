# MindHarbor — AI-Powered Mental Health Analytics Platform

MindHarbor is a non-diagnostic emotional support and reflection demo built with
Streamlit. It combines a VADER sentiment baseline, a DistilBERT emotion
classifier, a LangChain/ChromaDB retrieval pipeline, the OpenAI Responses API,
and local SQLite persistence.

## Current Phase 1 features

- Streamlit chat interface
- VADER positive/neutral/negative sentiment baseline
- Lazy-loaded DistilBERT emotion classification
- Deterministic fallback when the transformer model is unavailable
- OpenAI Responses API with a safe demo fallback when no API key is configured
- SQLite session, message, emotion, and safety-event storage
- Helpful/not-helpful feedback capture
- Matplotlib-based 7/30-day emotion dashboard
- CSV export and local profile deletion
- LangChain splitting and local Sentence Transformers embeddings
- Persistent ChromaDB retrieval with emotion/safety metadata filters
- Per-message retrieval provenance and expandable sources
- Fixed retrieval evaluation set with Hit@3 and MRR
- Versioned three-level English/Chinese safety routing and red-team regression set
- Unit tests that do not download a transformer model or call an external API

## Safety scope

This project is for educational support and self-reflection. It does not provide
medical diagnosis, treatment, medication advice, professional counseling, or
emergency services. The current safety classifier is a conservative engineering
prototype, not a validated clinical risk assessment.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit]
    UI --> S{Safety router v2}
    S -->|high| C[Crisis-support response]
    S -->|low / medium| E[VADER + DistilBERT]
    E --> R[LangChain + ChromaDB]
    R --> G[OpenAI Responses API]
    G --> UI
    UI --> DB[(SQLite)]
    E --> DB
    R --> DB
    S --> DB
    DB --> D[7/30-day trends + System dashboard]
```

The safety route executes before retrieval and generation. High-risk text bypasses
the ordinary RAG/chat path. SQLite stores versioned product events and retrieval
provenance; structured logs omit raw message content.

The current knowledge base is an intentionally small, traceable seed corpus. It
does not yet represent the resume's planned 1,200+ document collection.

## Local setup

Python 3.11 or 3.12 is recommended.

```bash
cd /Users/ruoheliu/mental-health-analytics
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Common engineering commands are available through `make`:

```bash
make test
make quality-gates
make smoke-app
make build-index
make eval-retrieval
make eval-retrieval-offline  # reuse an already downloaded embedding model
make eval-safety
make eval-emotion-checkpoint
make demo-product-metrics
make health
make train-smoke
```

Export the values from `.env` in your shell, or create
`.streamlit/secrets.toml` for deployment. Never commit an API key.

To run without an OpenAI API key:

```bash
streamlit run app.py
```

The app will use a clearly labeled deterministic demo reply. To enable generated
replies:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4o-mini"
streamlit run app.py
```

The OpenAI integration follows the official Python SDK pattern:

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model=model_name,
    instructions=system_instructions,
    input=conversation,
)
print(response.output_text)
```

Official reference: https://developers.openai.com/api/docs/quickstart

## Build and evaluate the RAG index

```bash
python scripts/build_index.py --reset
python scripts/evaluate_retrieval.py --k 3
```

The first build downloads the local embedding model into `data/model_cache/`.
The initial six-case seed evaluation currently reaches Hit@3 = 1.0 and MRR =
0.917. These numbers validate the pipeline wiring only; the set is too small and
too close to the seed corpus to support a broad quality claim.

The executable retrieval gate fails below Hit@3 = 0.80 or MRR = 0.70. A separate
GitHub Actions workflow builds an isolated index and runs this gate only when the
corpus, retrieval code, embedding code, cases, or dependencies change. This keeps
ordinary PR checks fast while still preventing silent retrieval regressions.
The offline Make target prevents the Hugging Face client from attempting metadata
network checks when the model is already cached.

## Run tests

```bash
pytest -q
```

## Evaluate safety routing

```bash
python scripts/evaluate_safety.py
```

The current 20-case hand-authored regression set covers direct intent, plans,
indirect distress, negation, quotation, third-person statements, metaphors, and
ordinary distress in English and Chinese. `safety-rules-v2` reaches 1.0 high-risk
precision and recall on this small set. This is a CI regression result, not evidence
of real-world or clinical validity. See `docs/safety-evaluation.md` for failure modes
and release requirements.

## Train and evaluate DistilBERT

Validate the complete training and artifact pipeline with a tiny balanced smoke
run:

```bash
python scripts/train_distilbert.py --smoke --cpu \
  --output-dir models/emotion-smoke
```

Run the reportable experiment separately:

```bash
python scripts/train_distilbert.py \
  --dataset-name dair-ai/emotion \
  --dataset-config split \
  --base-model distilbert/distilbert-base-uncased \
  --epochs 3 \
  --seed 42 \
  --output-dir models/emotion-v1
```

Each run saves the model, tokenizer, dataset fingerprints, split sizes,
hyperparameters, dependency versions, accuracy, macro F1, per-class metrics,
and confusion matrix. Set `EMOTION_MODEL=models/emotion-v1/model` to use the
fine-tuned checkpoint in the app.

The verified smoke run used 48/24/24 balanced train/validation/test examples and
only two optimization steps. Its 16.7% test accuracy is a pipeline check near
six-class chance performance and is intentionally not a resume metric.

## Evaluate the packaged DistilBERT checkpoint

The app's default third-party fine-tuned checkpoint can be evaluated independently
without retraining:

```bash
python scripts/evaluate_emotion_checkpoint.py \
  --cpu \
  --min-accuracy 0.89 \
  --min-macro-f1 0.85
```

On all 2,000 examples in the public `dair-ai/emotion` test split, the verified run
reached 92.7% accuracy and 88.25% macro F1 versus a 34.75% majority baseline.
Surprise was the weakest class at 68.18% recall, which is why the project does not
report accuracy alone. Results, the confusion matrix, dataset fingerprint,
dependency versions, checkpoint label mapping, and Git commit are saved under
`evaluation/results/emotion_checkpoint_v1/`.

This is a reproduction of a third-party fine-tuned checkpoint on a likely same-origin
benchmark—not evidence that this project trained the checkpoint, not external
validation, and not a clinical-performance result. A manual GitHub Actions workflow
reruns the full test under Python 3.11 and uploads the evidence artifact.

## Run the response-quality experiment

The experiment generates prompt-only and RAG responses for the same fixed
scenarios, randomizes them into A/B positions, and creates a blind human-review
sheet. A real API key is required; demo responses are deliberately rejected.

```bash
export OPENAI_API_KEY="your-key"
python scripts/run_response_experiment.py
```

After reviewers complete every 1–5 rubric field:

```bash
python scripts/score_response_experiment.py \
  --mapping evaluation/runs/response_experiment_TIMESTAMP.jsonl \
  --ratings evaluation/runs/human_review_TIMESTAMP.csv
```

This computes composite and per-dimension scores for prompt-only and RAG
variants. It is the evidence path for the resume's approximate 30% claim.

## Compute product metrics

Sessions are tagged with `APP_VERSION`. A session counts as complete after at
least three user messages or one explicit feedback event.

```bash
python scripts/product_metrics.py \
  --baseline prompt-only-v1 \
  --candidate rag-v1
```

The script reports both percentage-point change and relative improvement. It
returns `insufficient_data` instead of inventing a comparison when either
version is missing.

To verify the analytics pipeline without presenting generated behavior as user
evidence, create an isolated synthetic database:

```bash
python scripts/generate_synthetic_product_data.py --force
python scripts/product_metrics.py \
  --database-path evaluation/runs/synthetic_product_metrics.db
```

The designed fixture contains 80 sessions per version: 40/80 complete for
`prompt-only-v1` and 54/80 for `rag-v1`. It therefore reproduces the resume math
of 50% to 67.5%: +17.5 percentage points and +35% relative improvement. The
output also reports Wilson confidence intervals, an exploratory two-proportion
p-value, and an explicit warning that completion is an engagement proxy. These
records are labelled `[SYNTHETIC]` and the adjacent manifest says
`synthetic_demo_only`; they must never be described as observed user behavior.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | empty | Enables model-generated replies |
| `OPENAI_MODEL` | `gpt-4o-mini` | Configurable GPT-4-family model |
| `EMOTION_MODEL` | `bhadresh-savani/distilbert-base-uncased-emotion` | Hugging Face checkpoint |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding checkpoint |
| `CHROMA_PATH` | `data/chroma` | Persistent vector index |
| `CHROMA_COLLECTION` | `mental_health_seed_v1` | Versioned collection name |
| `DATABASE_PATH` | `data/app.db` | SQLite location |
| `SAVE_MESSAGE_CONTENT` | `true` | Whether raw chat text is stored |
| `APP_NAME` | `MindHarbor` | Display name |
| `APP_VERSION` | `rag-v1` | Experiment cohort/version tag |

## Important model limitation

The default VADER and DistilBERT models are English-first. Chinese keywords are
supported only in the deterministic fallback and first-pass safety rules. A
future multilingual or Chinese fine-tuned checkpoint can be swapped in through
`EMOTION_MODEL` because the classifier is isolated behind a service interface.

## Resume-aligned technical story

1. VADER establishes a fast, interpretable, training-free baseline.
2. A PyTorch DistilBERT checkpoint adds contextual emotion classification.
3. LangChain and ChromaDB provide filtered retrieval over a versioned corpus.
4. GPT-4-family generation turns classified emotion and retrieved evidence into
   a concise, non-diagnostic response.
5. Explicit ratings and implicit engagement signals drive product iteration.

The reported 89% accuracy, 30% response-quality improvement, and 35% relative
session-completion improvement must be tied to reproducible evaluation scripts
and documented datasets before being presented as measured results.

Detailed tradeoffs and the interview narrative are recorded in
`docs/architecture-decisions.md`.

System limitations, evaluation contracts, and release gates are recorded in
`MODEL_CARD.md`.

Phase-by-phase STAR stories, technical follow-ups, evidence links, and claim
boundaries for interviews are recorded in `docs/interview-stories.md`.

The emotion-model training contract is recorded in
`docs/emotion-model-experiment.md`.

Docker, Streamlit Community Cloud, health checks, CI scope, and production
migration triggers are documented in `docs/deployment.md`.

