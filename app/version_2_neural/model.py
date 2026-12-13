"""Multilingual XLM-R document-text classifier.

This model consumes extracted PDF text. It is not a layout-aware model and does
not process page images or bounding boxes. Fine-tuning requires labelled data.
"""

from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

MODEL_NAME = "FacebookAI/xlm-roberta-base"
LABELS = ["quote", "drawing", "specification", "bill_of_quantities", "contract", "other"]
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}


class DocumentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.encodings = tokenizer(texts, truncation=True, padding="max_length", max_length=max_length)
        self.labels = [LABEL2ID[label] for label in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


class NeuralDocumentClassifier:
    def __init__(self, model_name=MODEL_NAME, model=None, tokenizer=None):
        self.model_name = model_name
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = model or AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
        )

    def predict(self, text: str) -> dict:
        self.model.eval()
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            probabilities = torch.softmax(self.model(**inputs).logits, dim=-1)[0]
        score, index = torch.max(probabilities, dim=0)
        return {"category": ID2LABEL[int(index)], "confidence": float(score.cpu())}

    def save(self, output_dir):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    @classmethod
    def load(cls, model_dir):
        return cls(model_name=str(model_dir))


def train_model(texts, labels, output_dir, epochs=3, batch_size=4):
    invalid = set(labels) - set(LABELS)
    if invalid:
        raise ValueError(f"Unsupported categories: {sorted(invalid)}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    dataset = DocumentDataset(texts, labels, tokenizer)
    args = TrainingArguments(
        output_dir="artifacts/neural-training", num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, save_strategy="no",
        logging_steps=10, report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset)
    trainer.train()
    result = NeuralDocumentClassifier(model=model, tokenizer=tokenizer)
    result.save(output_dir)
    return result
