import json
from app import lambda_handler as handler


def test_missing_document_url_returns_400(monkeypatch):
    result = handler.lambda_handler({"metadata": {}})
    assert result["statusCode"] == 400
    assert "document_url" in json.loads(result["body"])["error"]
