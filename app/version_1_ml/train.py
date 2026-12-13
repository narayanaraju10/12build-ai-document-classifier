"""Train the baseline from the project labels CSV."""

import argparse
from pathlib import Path
import pandas as pd
from app.version_1_ml.classifier import TraditionalClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="data/labels.csv")
    parser.add_argument("--output", default="artifacts/traditional.joblib")
    args = parser.parse_args()
    frame = pd.read_csv(args.labels).dropna(subset=["file_path", "category"])
    train = frame[frame["split"].fillna("train") == "train"]
    if train.empty:
        raise SystemExit("No training rows found. Add labelled PDF paths to data/labels.csv first.")
    texts, labels = [], []
    from app.ingestion.pdf_extractor import extract_text_from_file
    for row in train.itertuples():
        texts.append(extract_text_from_file(row.file_path))
        labels.append(row.category)
    model = TraditionalClassifier().fit(texts, labels)
    model.save(args.output)
    print(f"Saved baseline model to {args.output} using {len(texts)} documents.")


if __name__ == "__main__":
    main()
