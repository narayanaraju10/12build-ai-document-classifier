"""Fine-tune XLM-R on the same labelled PDFs used by the baseline."""

import argparse
import pandas as pd
from app.ingestion.pdf_extractor import extract_text_from_file
from app.version_2_neural.model import train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="data/labels.csv")
    parser.add_argument("--output", default="artifacts/neural")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    frame = pd.read_csv(args.labels).dropna(subset=["file_path", "category"])
    train = frame[frame["split"].fillna("train") == "train"]
    if train.empty:
        raise SystemExit("No training rows found. Add labelled PDF paths to data/labels.csv first.")
    texts = [extract_text_from_file(path) for path in train["file_path"]]
    train_model(texts, train["category"].tolist(), args.output, args.epochs, args.batch_size)
    print(f"Fine-tuned multilingual XLM-R model saved to {args.output}.")


if __name__ == "__main__":
    main()
