"""Lightweight language identification for extracted document text."""

from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0
SUPPORTED_LANGUAGES = {"nl", "en"}


def detect_language(text: str) -> str:
    """Return 'nl', 'en', or 'unknown'. Detection is indicative, not ground truth."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) < 40:
        return "unknown"
    try:
        language = detect(cleaned[:5000])
    except LangDetectException:
        return "unknown"
    return language if language in SUPPORTED_LANGUAGES else "other"
