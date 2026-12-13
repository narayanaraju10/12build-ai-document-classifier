"""Extract text from PDF bytes or a local PDF file using PyMuPDF."""

from pathlib import Path
import fitz


def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    if not pdf_bytes:
        raise ValueError("The PDF is empty.")
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            pages = [page.get_text("text") for page in document]
    except Exception as exc:
        raise ValueError(f"Could not read PDF: {exc}") from exc
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError("No selectable text found. This may be a scanned PDF; OCR is not implemented yet.")
    return text


def extract_text_from_file(path: str | Path) -> str:
    return extract_text_from_bytes(Path(path).read_bytes())
