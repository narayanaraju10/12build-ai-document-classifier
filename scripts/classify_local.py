"""Classify a local PDF with a previously trained model."""

import argparse
import json
from app.ingestion.pdf_extractor import extract_text_from_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="Path to a local PDF document")
    parser.add_argument("--version", choices=["traditional", "neural"], default="traditional")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    text = extract_text_from_file(args.pdf)
    if args.version == "traditional":
        from app.version_1_ml.classifier import TraditionalClassifier
        model = TraditionalClassifier.load(args.model or "artifacts/traditional.joblib")
    else:
        from app.version_2_neural.model import NeuralDocumentClassifier
        model = NeuralDocumentClassifier.load(args.model or "artifacts/neural")
    print(json.dumps(model.predict(text), indent=2))


if __name__ == "__main__":
    main()
