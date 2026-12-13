# 12Build AI Document Classifier

A Python prototype for the six categories in the 12Build AI Engineer take-home case:

- `quote`
- `drawing`
- `specification`
- `bill_of_quantities`
- `contract`
- `other`

The repository contains two comparable approaches. Both consume text extracted from PDF documents and are designed for Dutch and English input.

## Model approaches

1. **Version 1 — traditional ML:** word and character TF-IDF features with Logistic Regression. Lightweight, fast, and a useful baseline.
2. **Version 2 — neural NLP:** multilingual XLM-RoBERTa fine-tuned for the six categories. It can represent Dutch and English text, but this implementation is text-based: it does not inspect page images, coordinates, or visual layout.

Neither model is pretrained specifically on the six 12Build document categories. Both must be trained on a manually labelled construction-document dataset before use.

## Project structure

```text
app/
  ingestion/          # PDF download and text extraction
  language/           # language identification helper
  version_1_ml/       # TF-IDF + Logistic Regression
  version_2_neural/   # multilingual XLM-R classifier
  lambda_handler.py   # AWS Lambda-compatible HTTP event handler
data/
  raw/dutch/          # add permitted Dutch PDF examples here
  raw/english/        # add permitted English PDF examples here
  raw/mixed/          # add mixed-language PDFs here
  labels.csv          # document labels and dataset split
scripts/              # evaluation utilities
tests/                # automated tests
evaluation/           # store evaluation output by language
artifacts/            # generated model files (not committed)
```

## Environment setup

Create and activate a virtual environment using your IDE, then install the baseline dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install pymupdf scikit-learn pandas joblib langdetect pytest
```

For the neural model, install the additional dependencies after confirming that a compatible PyTorch wheel is available for your Python and operating system:

```bash
python -m pip install torch transformers accelerate sentencepiece
```

The first neural-model run downloads the public XLM-RoBERTa checkpoint from Hugging Face and therefore needs internet access. Neural fine-tuning is more resource-intensive than the baseline.

## Add documents and labels

Put PDFs under the appropriate `data/raw/` language folder. Add one row per document to `data/labels.csv`:

| Column | Meaning |
|---|---|
| `document_id` | Unique document identifier |
| `file_path` | Path to the local PDF |
| `language` | `nl`, `en`, or `mixed` |
| `category` | One of the six labels above |
| `source_url` | Original public source URL |
| `license` | Licence or documented reuse terms |
| `split` | `train`, `validation`, or `test` |

Only use documents whose access and reuse terms permit your intended use. Verify every label manually. Keep documents from the same project/source in one split to reduce data leakage. The same document split must be used for both model versions.

## Train the baseline

From the repository root:

```bash
python -m app.version_1_ml.train
```

This writes `artifacts/traditional.joblib`.

## Train the neural model

```bash
python -m app.version_2_neural.train --epochs 3 --batch-size 4
```

This writes the fine-tuned model to `artifacts/neural/`. Adjust batch size and epochs to available hardware. The current neural implementation uses the first 512 tokens, so long-document chunking is a future improvement.

## Evaluate

The traditional-model evaluation script reads only the selected validation/test split:

```bash
python -m scripts.evaluate --version traditional --split test
```

It writes accuracy, per-class precision/recall/F1, confusion matrix, and language breakdown to `evaluation/combined/results.json`. Do not report metrics until a real held-out dataset exists. Results from tiny or unbalanced datasets are not reliable estimates of production performance.

## Lambda interface

The handler accepts an event containing `document_url`, or an API Gateway-style event with a JSON string in `body`. It downloads the PDF, extracts selectable text, and returns:

```json
{"category": "quote", "confidence": 0.82}
```

Select the model with environment variables:

- `MODEL_VERSION=traditional` and `MODEL_PATH=artifacts/traditional.joblib`
- `MODEL_VERSION=neural` and `MODEL_PATH=artifacts/neural`

A trained model must exist at the selected path. Scanned PDFs currently return an explanatory error because OCR has not yet been added. Confidence is the model's maximum class score and is not calibrated probability.

**Security note:** the example downloader enforces HTTP(S), a timeout, and a size limit. Before production deployment, add network-level SSRF protections (private/link-local/metadata IP blocking and an outbound host allow-list), authentication, structured logging, and appropriate Lambda packaging/model storage.

## Tests

```bash
python -m pytest
```

## Current limitations and next improvements

- No real documents or trained model weights are included in Git.
- Scanned PDFs need OCR.
- Neural inference currently uses a single 512-token sequence; chunking and page-level aggregation are not yet implemented.
- The neural model uses text only, not document layout or images.
- The download handler is a local/demo starting point and needs production SSRF controls.
- Add neural evaluation, calibration, class-wise error analysis, and a documented comparison once enough labelled data is available.
