"""Tests for Pydantic Settings configuration loading and secret masking."""

from pydantic import SecretStr

from backend.core.config import Settings


def test_settings_defaults_and_secret_masking() -> None:
    settings = Settings(
        _env_file=None,
        GROQ_API_KEY=SecretStr("gsk_example_secret_123456"),
        DATABASE_URL=SecretStr("postgresql://postgres:supersecret@localhost:5432/orbit_ai"),
    )

    assert settings.orbit_app_name == "ORBIT AI"
    assert settings.orbit_llm_provider == "groq"
    assert settings.orbit_default_model == "openai/gpt-oss-120b"
    assert settings.orbit_fallback_model == "openai/gpt-oss-20b"
    assert settings.orbit_default_temperature == 0.3

    # SecretStr prevents raw secret exposure in repr()
    rendered = repr(settings)
    assert "gsk_example_secret_123456" not in rendered
    assert "supersecret" not in rendered

    secrets = settings.get_secret_values()
    assert "gsk_example_secret_123456" in secrets
    assert "postgresql://postgres:supersecret@localhost:5432/orbit_ai" in secrets
