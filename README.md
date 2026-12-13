# 12Build AI Document Classifier

A prototype for classifying construction-related documents into the six categories from the 12Build take-home case: `quote`, `drawing`, `specification`, `bill_of_quantities`, `contract`, and `other`.

## Approaches

1. **Baseline ML:** TF-IDF + Logistic Regression.
2. **Neural model:** a multilingual pretrained Transformer. We will select the specific model after checking Dutch and English coverage, licence, and compatibility with the development environment.

## Languages

Dutch and English are supported in the project design. Evaluation will report Dutch, English, and combined results separately. Mixed-language documents will be included where suitable examples are available. Output labels remain in English.

## Structure

- `app/ingestion/`: document downloading and PDF text extraction.
- `app/version_1_ml/`: traditional ML baseline.
- `app/version_2_neural/`: neural classifier.
- `app/language/`: language utilities.
- `data/raw/`: source PDFs by language.
- `data/labels.csv`: document metadata, verified labels, source, licence, and split.
- `tests/`: automated tests.
- `evaluation/`: language-specific and combined evaluation.

## Dataset principles

Use publicly accessible documents only where reuse is permitted. Record each source and its licence or reuse terms. Manually verify labels. Keep documents from the same project or source together when splitting data to reduce leakage.

## Evaluation

Report accuracy, per-class precision/recall/F1, macro F1, and a confusion matrix. Confidence scores must not be described as calibrated probabilities unless calibration is tested.

## Status

Initial repository scaffold. Data collection, ingestion, both classifiers, and evaluation will be implemented incrementally.
