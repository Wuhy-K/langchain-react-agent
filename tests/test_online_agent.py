"""Online agent path tests using a scripted chat model instead of a real API call."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

import agent.react_agent as react_agent_module
from agent.react_agent import ReactAgent
from rag.rag_service import RagService


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content or "")


class ScriptedChatModel(BaseChatModel):
    responses: list = Field(default_factory=list)
    seen_system_prompts: list = Field(default_factory=list)
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system_text = ""
        for message in messages:
            if message.type == "system":
                system_text = _text(message.content)
                break
        self.seen_system_prompts.append(system_text)
        response = self.responses[min(self.index, len(self.responses) - 1)]
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=response)])


class FailingChatModel(ScriptedChatModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("simulated quota error")


def _make_agent(monkeypatch, service, fake_model):
    monkeypatch.setattr(react_agent_module, "create_chat_model", lambda: fake_model)
    monkeypatch.setattr(react_agent_module, "describe_llm_mode", lambda: "fake:scripted")
    return ReactAgent(service=service, use_llm=True)


def test_online_qa_tool_call_prompt_citations_and_validation(monkeypatch):
    service = RagService(use_embedding=False)
    fake_model = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "search_jd_knowledge",
            "args": {"query": "R23 岗位要求", "top_k": 2},
            "id": "call_1",
            "type": "tool_call",
        }]),
        AIMessage(content="R23 要求见 [来源: JD-R23#1]，编造引用 [来源: JD-R99#1]。"),
    ])
    agent = _make_agent(monkeypatch, service, fake_model)
    result = agent.ask("R23 的岗位要求是什么？")

    assert result.intent == "qa"
    assert result.mode == "fake:scripted"
    assert "招聘 JD 知识库问答 Agent" in fake_model.seen_system_prompts[0]
    assert any(step["type"] == "tool_call" and step["name"] == "search_jd_knowledge" for step in result.trace)
    assert any(source["id"].startswith("JD-R23#") for source in result.sources)
    assert "JD-R99#1" not in result.answer
    assert "参考来源：" in result.answer
    assert "JD-R99#1" in result.invalid_citations


def test_online_report_uses_report_prompt_and_report_tool(monkeypatch):
    service = RagService(use_embedding=False)
    fake_model = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "build_market_report_data",
            "args": {"direction": "AI", "top_n": 3},
            "id": "call_2",
            "type": "tool_call",
        }]),
        AIMessage(content="# AI 方向 JD 分析报告\n\nAI 岗位重视 Agent 与 RAG 项目经验 [来源: JD-R23#1]."),
    ])
    agent = _make_agent(monkeypatch, service, fake_model)
    result = agent.ask("生成 AI 方向 JD 分析报告")

    assert result.intent == "report"
    assert "招聘 JD 市场分析报告 Agent" in fake_model.seen_system_prompts[0]
    assert any(step["type"] == "tool_call" and step["name"] == "build_market_report_data" for step in result.trace)
    assert any(source["id"] == "JD-R23#1" for source in result.sources)
    assert "JD-R23#1" in result.answer
    assert not result.invalid_citations


def test_online_llm_failure_falls_back_to_offline(monkeypatch):
    service = RagService(use_embedding=False)
    agent = _make_agent(monkeypatch, service, FailingChatModel())
    result = agent.ask("R23 我还差什么？")

    assert result.intent == "match"
    assert result.mode.startswith("offline (fallback:")
    assert "R23" in result.answer and "匹配" in result.answer
    assert result.sources
    assert any(step["type"] == "llm_error" for step in result.trace)
