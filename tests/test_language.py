from app.language.detect import detect_language


def test_short_text_is_unknown():
    assert detect_language("hi") == "unknown"
