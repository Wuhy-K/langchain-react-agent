"""Tests for DeepSeek/OpenAI/OpenAI-compatible environment resolution."""

from model import factory

ENV_KEYS = [
    "LLM_PROVIDER",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
]


def _clear_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_deepseek_settings(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    settings = factory.resolve_llm_settings()
    assert settings is not None
    assert settings["provider"] == "deepseek"
    assert settings["model"] == "deepseek-chat"
    assert settings["base_url"] == "https://api.deepseek.com/v1"
    assert factory.describe_llm_mode() == "deepseek:deepseek-chat"


def test_openai_settings(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    settings = factory.resolve_llm_settings()
    assert settings is not None
    assert settings["provider"] == "openai"
    assert settings["model"] == "gpt-4o-mini"
    assert settings["base_url"] == "https://api.openai.com/v1"


def test_generic_openai_compatible_settings(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1/")
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    settings = factory.resolve_llm_settings()
    assert settings is not None
    assert settings["provider"] == "openai_compatible"
    assert settings["base_url"] == "https://example.com/v1"
    assert settings["model"] == "custom-model"
    assert factory.describe_llm_mode() == "openai_compatible:custom-model"


def test_offline_when_no_key(monkeypatch):
    _clear_env(monkeypatch)
    assert factory.resolve_llm_settings() is None
    assert factory.describe_llm_mode() == "offline"
    assert factory.create_chat_model() is None
