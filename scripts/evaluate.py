"""Evaluate a trained model on rows marked validation or test in labels.csv."""

import argparse
import json
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from app.ingestion.pdf_extractor import extract_text_from_file
from app.version_1_ml.classifier import TraditionalClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="data/labels.csv")
    parser.add_argument("--model", default="artifacts/traditional.joblib")
    parser.add_argument("--version", choices=["traditional"], default="traditional")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output", default="evaluation/combined/results.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.labels).dropna(subset=["file_path", "category"])
    frame = frame[frame["split"] == args.split]
    if frame.empty:
        raise SystemExit(f"No rows marked split={args.split!r} in {args.labels}.")
    model = TraditionalClassifier.load(args.model)
    texts = [extract_text_from_file(path) for path in frame["file_path"]]
    predictions = [model.predict(text)["category"] for text in texts]
    report = {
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
    from pathlib import Path
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"accuracy": report["accuracy"], "documents": len(frame), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
