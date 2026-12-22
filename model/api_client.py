"""Reusable chat API wrapper and connectivity check for configured LLM providers."""

import re
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from model.factory import create_chat_model, resolve_llm_settings

SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{3})[A-Za-z0-9_-]+")


def _redact(text: str) -> str:
    return SECRET_RE.sub(r"\1***", str(text or ""))


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content or "")


@tool
def ping_tool(city: str) -> str:
    """Return a fixed ping result for API connectivity testing."""
    return f"pong:{city}"


def call_llm(prompt: str, system_prompt: str | None = None) -> dict:
    """Call the configured chat model once and return text plus non-sensitive metadata."""
    settings = resolve_llm_settings()
    if not settings:
        raise RuntimeError(
            "未检测到 LLM API Key，请先复制 .env.example 为 .env，并填写 "
            "DEEPSEEK_API_KEY、OPENAI_API_KEY 或 LLM_API_KEY。"
        )
    model = create_chat_model()
    if model is None:
        raise RuntimeError("模型初始化失败，请检查 .env 中的 provider、base_url 与 model 配置。")

    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=prompt))

    started = time.perf_counter()
    response = model.invoke(messages)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return {
        "ok": True,
        "provider": settings["provider"],
        "model": settings["model"],
        "base_url": settings["base_url"],
        "content": _content_text(response.content).strip(),
        "latency_ms": elapsed_ms,
    }


def _check_tool_calling() -> dict:
    settings = resolve_llm_settings()
    model = create_chat_model()
    if not settings or model is None:
        return {"tool_calling_ok": False, "tool_calls": [], "error": "模型未初始化"}
    started = time.perf_counter()
    try:
        response = model.bind_tools([ping_tool]).invoke(
            "请调用 ping_tool 工具，参数 city 为「长沙」。只发起工具调用，不要直接回答。"
        )
        calls = [
            {"name": call.get("name", ""), "args": call.get("args", {})}
            for call in (getattr(response, "tool_calls", None) or [])
        ]
        return {
            "tool_calling_ok": any(call["name"] == "ping_tool" for call in calls),
            "tool_calls": calls,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }
    except Exception as exc:
        return {
            "tool_calling_ok": False,
            "tool_calls": [],
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "error": f"{type(exc).__name__}: {_redact(str(exc))}",
        }


def check_api_connection(
    prompt: str = "请只回复：API连接成功",
    system_prompt: str | None = None,
    check_tools: bool = False,
) -> dict:
    """Verify key configuration and a real completion call without exposing secrets."""
    settings = resolve_llm_settings()
    if not settings:
        return {
            "ok": False,
            "status": "not_configured",
            "provider": None,
            "model": None,
            "base_url": None,
            "message": (
                "未检测到 API Key。请复制 .env.example 为 .env，并填写 "
                "DEEPSEEK_API_KEY（或 OPENAI_API_KEY / LLM_API_KEY）。"
            ),
        }
    try:
        result = call_llm(prompt=prompt, system_prompt=system_prompt)
        result["status"] = "ok"
        result["message"] = "API 调用成功"
    except Exception as exc:
        return {
            "ok": False,
            "status": "error",
            "provider": settings["provider"],
            "model": settings["model"],
            "base_url": settings["base_url"],
            "error_type": type(exc).__name__,
            "message": _redact(str(exc)),
        }
    if check_tools:
        tool_result = _check_tool_calling()
        result.update(tool_result)
    return result
