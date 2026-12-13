import fitz
import pytest
from app.ingestion.pdf_extractor import extract_text_from_bytes


def test_extract_text_from_pdf_bytes():
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "This is a test construction quotation.")
    data = document.tobytes()
    document.close()
    assert "construction quotation" in extract_text_from_bytes(data)


def test_reject_empty_pdf_bytes():
    with pytest.raises(ValueError):
        extract_text_from_bytes(b"")
