"""Download a PDF from an HTTP(S) URL with a strict size limit.

For production, also enforce an outbound network allow-list and block private,
loopback, link-local and metadata-service IP ranges at the network layer.
"""

from urllib.parse import urlparse
from urllib.request import Request, urlopen

MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024
TIMEOUT_SECONDS = 15


def download_document(url: str, max_bytes: int = MAX_DOWNLOAD_BYTES) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("document_url must be a valid HTTP(S) URL.")
    request = Request(url, headers={"User-Agent": "12BuildDocumentClassifier/1.0"})
    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            content_type = response.headers.get("Content-Type", "").lower()
            declared_length = response.headers.get("Content-Length")
            if declared_length and int(declared_length) > max_bytes:
                raise ValueError("Document exceeds the maximum download size.")
            data = response.read(max_bytes + 1)
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Document download failed: {exc}") from exc
    if len(data) > max_bytes:
        raise ValueError("Document exceeds the maximum download size.")
    if not data.startswith(b"%PDF-") and "pdf" not in content_type:
        raise ValueError("The downloaded resource does not appear to be a PDF.")
    return data
