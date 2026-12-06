import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import DEVELOPMENT_API_KEY, Settings


def test_development_allows_default_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERNAL_API_KEY", raising=False)
    settings = Settings(_env_file=None, environment="development")
    assert settings.internal_api_key.get_secret_value() == DEVELOPMENT_API_KEY


@pytest.mark.parametrize("environment", ["production", "staging", "test", "preview"])
def test_non_development_rejects_implicit_default(
    environment: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INTERNAL_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="Configure INTERNAL_API_KEY"):
        Settings(_env_file=None, environment=environment)


@pytest.mark.parametrize("key", [DEVELOPMENT_API_KEY, f" {DEVELOPMENT_API_KEY} ", "  "])
def test_non_development_rejects_explicit_default_and_blank(key: str) -> None:
    with pytest.raises(ValidationError, match="Configure INTERNAL_API_KEY"):
        Settings(_env_file=None, environment="production", internal_api_key=key)


def test_production_accepts_private_key() -> None:
    key = SecretStr("example-non-default-test-key")
    settings = Settings(_env_file=None, environment="production", internal_api_key=key)
    assert settings.internal_api_key == key
