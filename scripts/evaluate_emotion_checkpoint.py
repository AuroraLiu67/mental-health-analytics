from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_distilbert import balanced_subset, write_confusion_matrix  # noqa: E402
from src.model_evaluation import (  # noqa: E402
    classification_metrics,
    detailed_classification_report,
)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unrecorded"


def checkpoint_label_order(id2label: dict, dataset_labels: list[str]) -> list[int]:
    """Return checkpoint-column indices ordered like the dataset labels."""
    normalized = {int(key): str(value).lower() for key, value in id2label.items()}
    if set(normalized.values()) == set(dataset_labels):
        return [
            next(index for index, name in normalized.items() if name == label)
            for label in dataset_labels
        ]
    generic = {index: f"label_{index}" for index in range(len(dataset_labels))}
    if normalized == generic:
        return list(range(len(dataset_labels)))
    raise ValueError(
        "Checkpoint labels do not match dataset labels: "
        f"checkpoint={normalized}, dataset={dataset_labels}"
    )


def evaluate(args: argparse.Namespace) -> dict:
    import datasets
    import torch
    import transformers
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dataset = load_dataset(args.dataset_name, args.dataset_config, split="test")
    label_names = list(dataset.features["label"].names)
    if args.balanced_limit_per_label:
        dataset = balanced_subset(dataset, args.balanced_limit_per_label, args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
    model.eval()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model.to(device)
    column_order = checkpoint_label_order(model.config.id2label, label_names)

    logits_batches = []
    labels = np.asarray(dataset["label"], dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(dataset), args.batch_size):
            texts = dataset[start : start + args.batch_size]["text"]
            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            raw_logits = model(**encoded).logits.detach().cpu().numpy()
            logits_batches.append(raw_logits[:, column_order])
    logits = np.concatenate(logits_batches, axis=0)

    summary = classification_metrics(logits, labels)
    detailed = detailed_classification_report(logits, labels, label_names)
    counts = np.bincount(labels, minlength=len(label_names))
    majority_accuracy = float(counts.max() / counts.sum())
    probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    predicted = np.argmax(logits, axis=-1)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        **summary,
        "majority_baseline_accuracy": majority_accuracy,
        "improvement_over_majority_accuracy_points": summary["accuracy"] - majority_accuracy,
        "per_class": detailed["per_class"],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_confusion_matrix(
        output_dir / "confusion_matrix.csv", detailed["confusion_matrix"], label_names
    )

    errors = []
    for index, (actual, prediction) in enumerate(zip(labels, predicted)):
        if actual != prediction:
            errors.append(
                {
                    "text": dataset[int(index)]["text"],
                    "actual": label_names[int(actual)],
                    "predicted": label_names[int(prediction)],
                    "confidence": float(probabilities[index, prediction]),
                }
            )
    errors.sort(key=lambda item: item["confidence"], reverse=True)
    with (output_dir / "high_confidence_errors.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["text", "actual", "predicted", "confidence"]
        )
        writer.writeheader()
        writer.writerows(errors[: args.max_errors])

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "checkpoint_only_held_out_test",
        "dataset_name": args.dataset_name,
        "dataset_config": args.dataset_config,
        "dataset_split": "test",
        "dataset_fingerprint": dataset._fingerprint,
        "test_examples": len(dataset),
        "balanced_limit_per_label": args.balanced_limit_per_label,
        "checkpoint": args.checkpoint,
        "checkpoint_label_mapping": model.config.id2label,
        "dataset_label_names": label_names,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "device": str(device),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "datasets_version": datasets.__version__,
        "git_commit": git_commit(),
        "limitations": [
            "The dataset and checkpoint may share training provenance; this is not external validation.",
            "The English six-class benchmark does not establish Chinese-language performance.",
            "Text emotion labels are not clinical mental-state measurements.",
        ],
    }
    (output_dir / "evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return {"metrics": metrics, "manifest": manifest, "output_dir": str(output_dir)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an emotion checkpoint on a held-out dataset split"
    )
    parser.add_argument("--dataset-name", default="dair-ai/emotion")
    parser.add_argument("--dataset-config", default="split")
    parser.add_argument(
        "--checkpoint", default="bhadresh-savani/distilbert-base-uncased-emotion"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "models" / "checkpoint-evaluation"
    )
    parser.add_argument("--balanced-limit-per-label", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-errors", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--min-accuracy", type=float)
    parser.add_argument("--min-macro-f1", type=float)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = evaluate(arguments)
    print(json.dumps(result, indent=2))
    failures = []
    if (
        arguments.min_accuracy is not None
        and result["metrics"]["accuracy"] < arguments.min_accuracy
    ):
        failures.append(
            f"accuracy {result['metrics']['accuracy']:.4f} < {arguments.min_accuracy:.4f}"
        )
    if (
        arguments.min_macro_f1 is not None
        and result["metrics"]["macro_f1"] < arguments.min_macro_f1
    ):
        failures.append(
            f"macro F1 {result['metrics']['macro_f1']:.4f} < {arguments.min_macro_f1:.4f}"
        )
    if failures:
        raise SystemExit("Emotion checkpoint gate failed: " + "; ".join(failures))
