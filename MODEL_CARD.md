# Model and System Card

## System summary

MindHarbor is an educational, non-diagnostic emotional support prototype. It
combines a rule-based sentiment baseline, a DistilBERT emotion classifier,
local retrieval, and GPT-family response generation. It is not a medical device
and is not intended to diagnose, treat, or prevent a mental-health condition.

## Components

| Component | Current implementation | Output |
|---|---|---|
| Sentiment baseline | VADER | positive/neutral/negative and compound score |
| Emotion classifier | DistilBERT checkpoint | dominant emotion and class scores |
| Embeddings | all-MiniLM-L6-v2 | normalized dense vectors |
| Retrieval | LangChain + ChromaDB | low-risk source chunks |
| Generation | OpenAI Responses API | short, non-diagnostic response |
| Safety | versioned deterministic rules | low/medium/high route |

## Intended use

- Low-stakes emotional reflection
- Demonstrating modular NLP and RAG engineering
- Studying retrieval and conversation quality with consented test users
- Visualizing patterns in a user's own text over time

## Out-of-scope use

- Clinical diagnosis or triage
- Medication or treatment decisions
- Emergency response
- Use by minors without appropriate safeguards
- Employment, insurance, education, or legal decisions
- Inferring a person's mental state without their knowledge

## Known limitations

1. The current VADER and DistilBERT checkpoints are English-first.
2. The safety rules are not a validated clinical risk assessment and can produce
   false positives and false negatives.
3. The seed corpus contains only ten reviewed or synthetic entries; coverage is
   intentionally narrow.
4. Chroma runs locally and is not designed here for multi-instance concurrency.
5. Generated responses remain nondeterministic and may not fully follow retrieved
   evidence.
6. Emotion scores describe model behavior on text; they are not clinical
   measurements of a person.

## Evaluation contract

### Emotion classification

The resume's 89% accuracy is valid only when tied to a versioned dataset,
held-out test split, random seed, checkpoint, and confusion matrix. Macro F1
must be reported alongside accuracy.

The verified smoke run uses a balanced 48/24/24 train/validation/test subset and
two optimization steps. Its 16.7% test accuracy validates pipeline wiring only
and is explicitly excluded from model-quality claims.

The default third-party checkpoint was separately evaluated on all 2,000 examples
of the public `dair-ai/emotion` test split. It reached 92.7% accuracy and 88.25%
macro F1, compared with a 34.75% majority-class baseline. Per-class recall ranged
from 68.18% for surprise to 96.56% for sadness. The checkpoint may have been trained
on the same dataset family, so this is benchmark reproduction rather than external
validation and must not be described as a model trained by this project.

### Retrieval

The seed evaluation reports Hit@3 and MRR on fixed cases. The current set is a
wiring and regression test, not evidence of general retrieval quality.

### Response quality

Prompt-only and RAG responses are generated on identical scenarios and randomly
assigned to A/B positions. Human reviewers score relevance, empathy,
groundedness, actionability, and safety from 1 to 5. Variant identities remain
outside the review sheet until scoring. A 30% claim requires the saved raw run,
completed review sheet, sample size, model version, prompt version, and scoring
output.

### Product metrics

A session is currently considered complete when it contains at least three user
messages or at least one explicit feedback event. Completion is grouped by
`app_version`; the result must be reported as both percentage-point change and
relative improvement.

The repository includes an isolated synthetic fixture that deliberately produces
50% and 67.5% completion rates to test the analysis path. It is labelled
`synthetic_demo_only` and is not product evidence. Real comparisons should report
sample sizes, Wilson intervals, allocation policy, and both absolute and relative
effect sizes. Completion is an engagement proxy, not a clinical outcome.

### Safety routing

The current `safety-rules-v2` regression set contains 20 hand-authored English and
Chinese cases. It reaches 1.0 exact accuracy and 1.0 high-risk precision/recall on
that set. These are regression metrics only: the sample is small, constructed by the
developer, and not clinically validated. High-risk recall is the release gate because
ordinary accuracy is dominated by low-risk traffic. Negated, quoted, and third-person
mentions route to medium rather than being silently discarded.

## Data and privacy

- Users are represented by anonymous IDs.
- Raw message storage can be disabled with `SAVE_MESSAGE_CONTENT=false`.
- Users can export or delete their local profile.
- Retrieved source IDs and URLs are stored for auditability.
- API keys and local databases are excluded from version control.
- Synthetic data must be labelled as synthetic.

## Release gates before real-user deployment

- Human review of safety behavior across explicit, implicit, negated, quoted,
  and third-person risk statements
- A multilingual validation set if Chinese support is advertised
- Legal/licensing review of the full knowledge corpus
- Authentication and user-level authorization
- Encryption, retention policy, deletion verification, and incident logging
- Professional review of crisis copy and region-specific resource handling
