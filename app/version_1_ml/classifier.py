"""Traditional multilingual baseline: word/character TF-IDF + Logistic Regression."""

from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

CATEGORIES = [
    "quote", "drawing", "specification",
    "bill_of_quantities", "contract", "other",
]


def build_model() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=120000,
                                 strip_accents="unicode", sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1,
                                 max_features=80000, sublinear_tf=True)),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


class TraditionalClassifier:
    def __init__(self, model: Pipeline | None = None):
        self.model = model or build_model()

    def fit(self, texts: list[str], labels: list[str]):
        invalid = set(labels) - set(CATEGORIES)
        if invalid:
            raise ValueError(f"Unsupported categories: {sorted(invalid)}")
        if len(set(labels)) < 2:
            raise ValueError("Training requires at least two distinct categories.")
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must have the same non-zero length.")
        self.model.fit(texts, labels)
        return self

    def predict(self, text: str) -> dict:
        probabilities = self.model.predict_proba([text])[0]
        index = probabilities.argmax()
        return {"category": str(self.model.classes_[index]), "confidence": float(probabilities[index])}

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str | Path):
        return cls(joblib.load(path))
