"""LangChain ReAct agent with intent routing, dynamic prompts and offline fallback."""

import re
import time
from dataclasses import asdict, dataclass, field
from typing import TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

from agent.offline import respond_offline
from agent.router import INTENT_LABELS, route_query
from agent.tools.agent_tools import build_tools
from agent.tools.middleware import intent_prompt_switch, log_before_model, monitor_tool
from model.factory import create_chat_model, describe_llm_mode
from rag.citations import finalize_answer
from rag.rag_service import RagService, get_rag_service
from utils.logger_handler import logger
from utils.prompt_loader import load_prompt

SOURCE_ID_RE = re.compile(r"(?:JD-R\d{2}#\d+|DOC-[^#\[\]\"'\s,]+#\d+)")


class AgentContext(TypedDict, total=False):
    intent: str
    direction: str


@dataclass
class AgentResult:
    answer: str
    sources: list[dict] = field(default_factory=list)
    intent: str = "qa"
    mode: str = "offline"
    trace: list[dict] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    route: dict = field(default_factory=dict)
    elapsed_ms: int = 0

    @property
    def intent_label(self) -> str:
        return INTENT_LABELS.get(self.intent, self.intent)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["intent_label"] = self.intent_label
        return data


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content or "")


class ReactAgent:
    def __init__(self, service: RagService | None = None, use_llm: bool = True):
        self.service = service or get_rag_service()
        self.chat_model = create_chat_model() if use_llm else None
        self.mode = describe_llm_mode() if self.chat_model is not None else "offline"
        self.agent = None
        if self.chat_model is not None:
            try:
                self.agent = create_agent(
                    model=self.chat_model,
                    system_prompt=load_prompt("qa"),
                    tools=build_tools(self.service),
                    middleware=[monitor_tool, log_before_model, intent_prompt_switch],
                    context_schema=AgentContext,
                )
            except Exception as exc:
                logger.error("[agent] failed to build LangChain agent, use offline mode: %s", exc)
                self.agent = None
                self.mode = "offline"

    def _offline_result(self, query: str, route, mode: str, started: float, trace_prefix: list[dict] | None = None) -> AgentResult:
        offline = respond_offline(self.service, query, route)
        trace = list(trace_prefix or [])
        trace.extend(offline.get("trace", []))
        return AgentResult(
            answer=offline["answer"],
            sources=offline.get("sources", []),
            intent=route.intent,
            mode=mode,
            trace=trace,
            cited_ids=offline.get("cited_ids", []),
            invalid_citations=offline.get("invalid_ids", []),
            route=route.to_dict(),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    def _invoke_online(self, query: str, route, started: float) -> AgentResult:
        state = self.agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            context={"intent": route.intent, "direction": route.direction or ""},
        )
        messages = state.get("messages", [])
        trace: list[dict] = [{"type": "route", **route.to_dict()}]
        retrieved_ids: list[str] = []
        final_answer = ""

        for message in messages:
            if isinstance(message, AIMessage):
                tool_calls = getattr(message, "tool_calls", None) or []
                for call in tool_calls:
                    trace.append({
                        "type": "tool_call",
                        "name": call.get("name", ""),
                        "args": call.get("args", {}),
                    })
                text = _message_text(message.content).strip()
                if text and not tool_calls:
                    final_answer = text
            elif isinstance(message, ToolMessage):
                output = _message_text(message.content)
                found_ids = [source_id for source_id in SOURCE_ID_RE.findall(output) if source_id in self.service.chunks_by_id]
                unique_ids = list(dict.fromkeys(found_ids))
                for source_id in unique_ids:
                    if source_id not in retrieved_ids:
                        retrieved_ids.append(source_id)
                trace.append({
                    "type": "tool_result",
                    "name": getattr(message, "name", "") or "tool",
                    "source_count": len(unique_ids),
                })

        sources = self.service.sources_for_ids(retrieved_ids)
        if not final_answer:
            final_answer = "模型未返回有效答案，已保留检索到的来源供核对。"
        finalized = finalize_answer(final_answer, sources)
        trace.append({"type": "final", "cited_ids": finalized["cited_ids"]})
        return AgentResult(
            answer=finalized["answer"],
            sources=finalized["sources"],
            intent=route.intent,
            mode=self.mode,
            trace=trace,
            cited_ids=finalized["cited_ids"],
            invalid_citations=finalized["invalid_ids"],
            route=route.to_dict(),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    def ask(self, query: str) -> AgentResult:
        started = time.perf_counter()
        route = route_query(query, set(self.service.jobs_by_id))
        if self.agent is None:
            return self._offline_result(query, route, "offline", started)
        try:
            result = self._invoke_online(query, route, started)
            logger.info(
                "[agent] intent=%s mode=%s citations=%s invalid=%s elapsed_ms=%s",
                result.intent,
                result.mode,
                len(result.cited_ids),
                len(result.invalid_citations),
                result.elapsed_ms,
            )
            return result
        except Exception as exc:
            logger.error("[agent] LLM call failed, falling back to offline mode: %s", exc)
            fallback_trace = [{"type": "route", **route.to_dict()}, {"type": "llm_error", "error": type(exc).__name__}]
            return self._offline_result(query, route, f"offline (fallback: {type(exc).__name__})", started, fallback_trace)


if __name__ == "__main__":
    agent = ReactAgent()
    for test_query in ("AI 方向岗位需要哪些能力？", "R23 我还差什么？", "对比 R23 和 R18", "生成长沙数据类实习 JD 分析报告"):
        result = agent.ask(test_query)
        print("=" * 80)
        print(test_query)
        print(f"[intent={result.intent_label} mode={result.mode}]")
        print(result.answer[:600])
