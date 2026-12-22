"""Chat model factory for DeepSeek and OpenAI-compatible endpoints."""

import os
from typing import Optional

from langchain_openai import ChatOpenAI

from utils.config_handler import llm_conf
from utils.logger_handler import logger


def resolve_llm_settings() -> Optional[dict]:
    """Resolve provider settings from environment variables with YAML defaults."""
    explicit_provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    generic_key = (os.getenv("LLM_API_KEY") or "").strip()
    deepseek_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()

    if explicit_provider in {"deepseek", "openai", "openai_compatible"}:
        provider = explicit_provider
    elif generic_key:
        provider = "openai_compatible"
    elif deepseek_key:
        provider = "deepseek"
    elif openai_key:
        provider = "openai"
    else:
        return None

    provider_conf = llm_conf.get(provider, {})
    if provider == "deepseek":
        api_key = generic_key or deepseek_key
        base_url = os.getenv("LLM_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL") or provider_conf.get("base_url")
        model = os.getenv("LLM_MODEL") or provider_conf.get("model")
    elif provider == "openai":
        api_key = generic_key or openai_key
        base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or provider_conf.get("base_url")
        model = os.getenv("LLM_MODEL") or provider_conf.get("model")
    else:
        api_key = generic_key
        base_url = os.getenv("LLM_BASE_URL") or provider_conf.get("base_url")
        model = os.getenv("LLM_MODEL") or provider_conf.get("model")

    if not api_key:
        logger.warning("[llm] API key is missing for provider=%s, falling back to offline mode", provider)
        return None
    if not base_url or not model:
        logger.warning("[llm] base_url or model is missing for provider=%s, falling back to offline mode", provider)
        return None

    return {
        "provider": provider,
        "api_key": api_key,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "temperature": float(os.getenv("LLM_TEMPERATURE", llm_conf.get("temperature", 0.1))),
    }


def describe_llm_mode() -> str:
    settings = resolve_llm_settings()
    if not settings:
        return "offline"
    return f"{settings['provider']}:{settings['model']}"


def create_chat_model() -> Optional[ChatOpenAI]:
    settings = resolve_llm_settings()
    if not settings:
        return None
    try:
        return ChatOpenAI(
            model=settings["model"],
            api_key=settings["api_key"],
            base_url=settings["base_url"],
            temperature=settings["temperature"],
            timeout=llm_conf.get("request_timeout", 60),
            max_retries=llm_conf.get("max_retries", 1),
        )
    except Exception as exc:
        logger.error("[llm] failed to create chat model: %s", exc)
        return None
