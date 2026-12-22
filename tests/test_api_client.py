"""Tests for API configuration checks that never call a real external API."""

import pytest

from model.api_client import call_llm, check_api_connection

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


def test_check_api_connection_without_key(monkeypatch):
    _clear_env(monkeypatch)
    result = check_api_connection()
    assert result["ok"] is False
    assert result["status"] == "not_configured"
    assert "DEEPSEEK_API_KEY" in result["message"]


def test_call_llm_without_key_raises(monkeypatch):
    _clear_env(monkeypatch)
    with pytest.raises(RuntimeError, match="未检测到 LLM API Key"):
        call_llm("hello")
