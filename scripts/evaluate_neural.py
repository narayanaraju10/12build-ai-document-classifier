"""Evaluate the fine-tuned neural model on the held-out CSV split."""

import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from app.ingestion.pdf_extractor import extract_text_from_file
from app.version_2_neural.model import NeuralDocumentClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="data/labels.csv")
    parser.add_argument("--model", default="artifacts/neural")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output", default="evaluation/combined/neural_results.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.labels).dropna(subset=["file_path", "category"])
    frame = frame[frame["split"] == args.split]
    if frame.empty:
        raise SystemExit(f"No rows marked split={args.split!r} in {args.labels}.")
    model = NeuralDocumentClassifier.load(args.model)
    texts = [extract_text_from_file(path) for path in frame["file_path"]]
    predictions = [model.predict(text)["category"] for text in texts]
    report = {
        "model": "multilingual XLM-RoBERTa",
        "split": args.split,
        "documents": len(frame),
        "accuracy": accuracy_score(frame["category"], predictions),
        "classification_report": classification_report(frame["category"], predictions, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(frame["category"], predictions).tolist(),
        "labels": sorted(set(frame["category"]) | set(predictions)),
    }
    by_language = {}
    for language, group in frame.assign(prediction=predictions).groupby("language"):
        by_language[str(language)] = {
            "documents": len(group),
            "accuracy": accuracy_score(group["category"], group["prediction"]),
        }
    report["by_language"] = by_language
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"accuracy": report["accuracy"], "documents": len(frame), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
