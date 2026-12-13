import pytest
from app.version_1_ml.classifier import TraditionalClassifier


def test_baseline_rejects_unknown_labels():
    with pytest.raises(ValueError, match="Unsupported categories"):
        TraditionalClassifier().fit(["some document text"], ["unknown_label"])


def test_baseline_requires_multiple_classes():
    with pytest.raises(ValueError, match="two distinct categories"):
        TraditionalClassifier().fit(["one quote text"], ["quote"])
