from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.model_evaluation import (  # noqa: E402
    classification_metrics,
    detailed_classification_report,
)


def balanced_subset(dataset, per_label: int, seed: int):
    """Select at most N examples per label for a deterministic smoke run."""
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = {}
    for index, label in enumerate(dataset["label"]):
        by_label.setdefault(int(label), []).append(index)
    selected = []
    for indices in by_label.values():
        rng.shuffle(indices)
        selected.extend(indices[:per_label])
    rng.shuffle(selected)
    return dataset.select(selected)


def write_confusion_matrix(path: Path, matrix: list[list[int]], labels: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual/predicted", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def train(args: argparse.Namespace) -> dict:
    import datasets
    import torch
    import transformers
    from datasets import load_dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    dataset = load_dataset(args.dataset_name, args.dataset_config)
    required_splits = {"train", "validation", "test"}
    missing = required_splits - dataset.keys()
    if missing:
        raise ValueError(f"Dataset is missing required splits: {sorted(missing)}")

    label_feature = dataset["train"].features["label"]
    label_names = list(label_feature.names)
    if args.smoke:
        dataset["train"] = balanced_subset(dataset["train"], 8, args.seed)
        dataset["validation"] = balanced_subset(dataset["validation"], 4, args.seed)
        dataset["test"] = balanced_subset(dataset["test"], 4, args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    tokenized = dataset.map(tokenize, batched=True)
    id2label = {index: label for index, label in enumerate(label_names)}
    label2id = {label: index for index, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        eval_strategy="steps" if args.smoke else "epoch",
        eval_steps=1 if args.smoke else None,
        save_strategy="no" if args.smoke else "epoch",
        load_best_model_at_end=not args.smoke,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        max_steps=2 if args.smoke else -1,
        logging_steps=1 if args.smoke else 50,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        use_cpu=args.cpu,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=lambda prediction: classification_metrics(
            prediction.predictions, prediction.label_ids
        ),
    )
    trainer.train()
    prediction = trainer.predict(tokenized["test"])
    summary = classification_metrics(prediction.predictions, prediction.label_ids)
    detailed = detailed_classification_report(
        prediction.predictions,
        prediction.label_ids,
        label_names,
    )
    metrics = {**summary, **detailed["per_class"]}

    model_dir = output_dir / "model"
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_confusion_matrix(
        output_dir / "confusion_matrix.csv",
        detailed["confusion_matrix"],
        label_names,
    )
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if args.smoke else "full",
        "dataset_name": args.dataset_name,
        "dataset_config": args.dataset_config,
        "dataset_fingerprints": {
            split: tokenized[split]._fingerprint for split in required_splits
        },
        "split_sizes": {split: len(tokenized[split]) for split in required_splits},
        "base_model": args.base_model,
        "label_names": label_names,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "max_length": args.max_length,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "datasets_version": datasets.__version__,
        "git_commit": os.getenv("GIT_COMMIT", "unrecorded"),
    }
    (output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return {"metrics": summary, "output_dir": str(output_dir), "manifest": manifest}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for emotion classification")
    parser.add_argument("--dataset-name", default="dair-ai/emotion")
    parser.add_argument("--dataset-config", default="split")
    parser.add_argument("--base-model", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "emotion-v1")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    result = train(parse_args())
    print(json.dumps(result, indent=2))
