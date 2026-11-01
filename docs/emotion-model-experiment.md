# DistilBERT Emotion Model Experiment Contract

This document defines what must exist before reporting the resume's 89%
emotion-classification accuracy.

## Independent checkpoint evaluation

`scripts/evaluate_emotion_checkpoint.py` evaluates the packaged fine-tuned model
on the dataset test split without training or reading the train split. It records
the dataset fingerprint, checkpoint mapping, majority baseline, macro and per-class
metrics, confusion matrix, high-confidence errors, dependencies, and Git commit.

The verified full run used 2,000 test examples and produced 92.7% accuracy and
88.25% macro F1. The 34.75% majority baseline demonstrates why the result is not
merely class-frequency prediction. However, the checkpoint and benchmark may share
training provenance, so this remains same-origin benchmark reproduction rather than
external validation or evidence that this project trained the checkpoint.

The local evidence artifact records Python 3.9.6 because that was the available
local virtual environment. The repository runtime contract remains Python 3.11;
the manual CI workflow exists to reproduce the evaluation under that environment.

## Task definition

- Single-label, six-class text classification
- Labels are supplied by the selected dataset and written into the experiment
  manifest
- Sentiment polarity from VADER is a separate baseline and is not used as a
  DistilBERT input feature

## Default experiment

```bash
python scripts/train_distilbert.py \
  --dataset-name dair-ai/emotion \
  --dataset-config split \
  --base-model distilbert/distilbert-base-uncased \
  --epochs 3 \
  --seed 42
```

The default uses the dataset's existing train, validation, and test splits. If a
different dataset lacks official splits, create them with a fixed seed and
stratify by label. Never tune hyperparameters against the final test split.

## Smoke validation

```bash
python scripts/train_distilbert.py --smoke --cpu \
  --output-dir models/emotion-smoke
```

Smoke mode samples a small balanced subset and runs only two optimization steps.
Its metrics verify pipeline wiring only and must not be placed on a resume.

## Required artifacts

Every reportable run must contain:

- `model/` — saved checkpoint and tokenizer
- `metrics.json` — accuracy, macro metrics, and per-class metrics
- `confusion_matrix.csv` — error distribution by label
- `experiment_manifest.json` — dataset fingerprints, split sizes,
  hyperparameters, versions, seed, and commit identifier

## Metric interpretation

- Accuracy answers how often the top predicted label is correct.
- Macro F1 gives every class equal weight and exposes poor minority-class
  performance.
- Per-class recall identifies emotions the model frequently misses.
- The confusion matrix reveals systematic confusion, such as fear vs sadness.

An 89% accuracy result is not enough by itself. The interview answer should also
state the test sample size, macro F1, weakest class, and one error pattern.

## Engineering tradeoffs

### DistilBERT instead of full BERT

DistilBERT reduces inference and fine-tuning cost while retaining contextual
representations. The tradeoff is potentially lower ceiling performance. For an
interactive MVP, latency and deployability are part of model quality.

### Official dataset split instead of a new random split

An official split improves comparability and avoids accidental test leakage.
When an official split is unavailable, a seeded stratified split is preferred.

### Maximum sequence length of 128

Most chat turns are short, so 128 tokens lowers memory and latency. The cost is
truncation of long journal entries. Log input-length percentiles before raising
or lowering this limit.

### Accuracy plus macro F1

Accuracy maps to the existing resume statement, while macro F1 protects against
a majority class hiding weak performance elsewhere.

## Interview failure story

A plausible error-analysis narrative must come from the actual confusion matrix.
For example, only say that fear and sadness were confused if the saved matrix
shows it. The response should follow this structure:

1. identify the weakest class or confusion pair;
2. inspect representative errors;
3. determine whether the cause is label ambiguity, class imbalance, truncation,
   or domain shift;
4. choose a targeted intervention;
5. re-run on the unchanged test set only after model selection is complete.

## Domain-shift limitation

An English emotion benchmark is not the same distribution as real mental-health
conversations or Chinese text. Before advertising either use case, create a
separate, consented, domain-specific validation set and report sliced metrics.
