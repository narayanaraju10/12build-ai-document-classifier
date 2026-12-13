"""AWS Lambda-compatible entry point; also runnable locally with a JSON event."""

import json
import os
from pathlib import Path
from app.ingestion.downloader import download_document
from app.ingestion.pdf_extractor import extract_text_from_bytes

_MODEL = None
_MODEL_VERSION = None


def _load_model():
    global _MODEL, _MODEL_VERSION
    version = os.getenv("MODEL_VERSION", "traditional").lower()
    if _MODEL is not None and _MODEL_VERSION == version:
        return _MODEL
    if version == "traditional":
        from app.version_1_ml.classifier import TraditionalClassifier
        path = os.getenv("MODEL_PATH", "artifacts/traditional.joblib")
        if not Path(path).exists():
            raise FileNotFoundError(f"Model not found at {path}. Train it first.")
        _MODEL = TraditionalClassifier.load(path)
    elif version == "neural":
        from app.version_2_neural.model import NeuralDocumentClassifier
        path = os.getenv("MODEL_PATH", "artifacts/neural")
        if not Path(path).exists():
            raise FileNotFoundError(f"Model not found at {path}. Fine-tune it first.")
        _MODEL = NeuralDocumentClassifier.load(path)
    else:
        raise ValueError("MODEL_VERSION must be 'traditional' or 'neural'.")
    _MODEL_VERSION = version
    return _MODEL


def classify_text(text: str) -> dict:
    return _load_model().predict(text)


def lambda_handler(event, context=None):
    try:
        body = event
        if isinstance(event, dict) and "body" in event:
            body = event["body"]
        if isinstance(body, str):
            body = json.loads(body)
        document_url = body["document_url"]
        pdf_bytes = download_document(document_url)
        text = extract_text_from_bytes(pdf_bytes)
        prediction = classify_text(text)
        response = {
            "category": prediction["category"],
            "confidence": round(prediction["confidence"], 4),
        }
        return {"statusCode": 200, "body": json.dumps(response)}
    except (KeyError, json.JSONDecodeError, ValueError) as exc:
        return {"statusCode": 400, "body": json.dumps({"error": str(exc)})}
    except FileNotFoundError as exc:
        return {"statusCode": 503, "body": json.dumps({"error": str(exc)})}
    except Exception as exc:
        return {"statusCode": 500, "body": json.dumps({"error": str(exc)})}
