"""Agent middleware: tool logging, model call logging and intent-aware prompt switching."""

from collections.abc import Mapping
from typing import Callable

from langchain.agents import AgentState
from langchain.agents.middleware import ModelRequest, before_model, dynamic_prompt, wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from langgraph.runtime import Runtime

from utils.logger_handler import logger
from utils.prompt_loader import load_prompt


def _context_value(context, key: str, default=None):
    if context is None:
        return default
    if isinstance(context, Mapping):
        return context.get(key, default)
    return getattr(context, key, default)


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    tool_name = request.tool_call["name"]
    logger.info("[tool monitor] call=%s args=%s", tool_name, request.tool_call.get("args"))
    try:
        result = handler(request)
        logger.info("[tool monitor] success=%s", tool_name)
        return result
    except Exception as exc:
        logger.error("[tool monitor] failed=%s error=%s", tool_name, exc)
        raise


@before_model
def log_before_model(state: AgentState, runtime: Runtime):
    logger.info("[log_before_model] messages=%s", len(state["messages"]))
    return None


@dynamic_prompt
def intent_prompt_switch(request: ModelRequest) -> str:
    intent = _context_value(request.runtime.context, "intent", "qa")
    return load_prompt(intent)
