import pytest

from backend.rag_service.config import Settings


def test_blank_values_count_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")

    settings = Settings(_env_file=None)

    assert settings.qdrant_api_key is None
    assert settings.groq_api_key is None


def test_key_is_hidden_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")

    assert "secret-value" not in repr(Settings(_env_file=None))
