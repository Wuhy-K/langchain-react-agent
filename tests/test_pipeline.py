"""Minimal tests for data loading, retrieval, citations and offline agent responses."""

import numpy as np
import pytest

from agent.react_agent import ReactAgent
from agent.router import route_query
from agent.tools.agent_tools import build_tools
from evaluation.evaluate_retrieval import evaluate
from rag.citations import finalize_answer
from rag.rag_service import RagService
from rag.retriever import HybridRetriever


@pytest.fixture(scope="module")
def service():
    return RagService(use_embedding=False)


class FakeEmbeddingClient:
    def embed(self, texts):
        vectors = []
        for text in texts:
            vec = np.array([
                str(text).count("Python"),
                str(text).count("SQL"),
                str(text).count("AI"),
                str(text).count("Excel"),
                str(text).count("测试"),
            ], dtype=np.float32)
            if vec.sum() == 0:
                vec[0] = 1.0
            vectors.append(vec / np.linalg.norm(vec))
        return np.asarray(vectors, dtype=np.float32)


def test_personal_data_replaced_and_chunked(service):
    stats = service.stats()
    assert stats["jobs"] == 13
    assert stats["documents"] == 3
    assert stats["skills"] == 29
    assert stats["chunks"] == len(service.chunks)
    assert stats["chunks"] > 50
    assert "扫地机器人" not in "".join(chunk.text for chunk in service.chunks)
    assert {"R18", "R22", "R23"}.issubset(service.jobs_by_id)
    assert len({chunk.id for chunk in service.chunks}) == len(service.chunks)

    job_chunks = service.get_job_chunks("R23")
    assert job_chunks
    assert all(chunk.kind == "jd" and chunk.job_id == "R23" for chunk in job_chunks)
    assert any(chunk.section == "任职要求" for chunk in job_chunks)
    assert all(chunk.id.startswith("JD-R23#") for chunk in job_chunks)

    doc_chunks = [chunk for chunk in service.chunks if chunk.kind == "doc"]
    assert all(chunk.id.startswith("DOC-") for chunk in doc_chunks)


def test_sparse_retrieval_job_id_and_document(service):
    job_hits = service.search("R23 AI实习生的岗位要求是什么？", top_k=3)
    assert job_hits[0]["id"].startswith("JD-R23#")
    assert job_hits[0]["section"] == "任职要求"
    assert "job_id" in job_hits[0]["boosts"]

    doc_hits = service.search("油猴脚本有哪些禁投规则？", top_k=3)
    assert doc_hits[0]["id"].startswith("DOC-BOSS油猴脚本说明#")


def test_hybrid_retrieval_with_fake_embeddings(service):
    retriever = HybridRetriever(service.chunks, FakeEmbeddingClient())
    assert retriever.backend == "hybrid"
    results = retriever.search("R23 AI实习生 岗位要求", top_k=3)
    assert results
    assert results[0].chunk.id.startswith("JD-R23#")
    assert results[0].dense_score > 0
    assert results[0].sparse_score > 0


def test_citation_validation_and_footer():
    sources = [{"id": "JD-R23#1"}, {"id": "JD-R18#1"}]
    result = finalize_answer("结论一 [来源: JD-R23#1]，编造来源 [来源: JD-R99#1]。", sources)
    assert "JD-R99#1" not in result["answer"]
    assert "JD-R23#1" in result["answer"]
    assert result["invalid_ids"] == ["JD-R99#1"]
    assert "参考来源：" in result["answer"]
    assert result["sources"][0]["id"] == "JD-R23#1"

    fallback = finalize_answer("没有标注引用的回答", sources)
    assert fallback["cited_ids"] == ["JD-R23#1", "JD-R18#1"]
    assert "参考来源：" in fallback["answer"]


def test_router_intents():
    assert route_query("AI 方向岗位需要哪些能力？").intent == "qa"
    assert route_query("R23 我还差什么？").intent == "match"

    compare = route_query("对比 R23 和 R18")
    assert compare.intent == "compare"
    assert compare.job_ids == ("R23", "R18")

    report = route_query("生成长沙数据类实习 JD 分析报告")
    assert report.intent == "report"
    assert report.direction is None

    ai_report = route_query("生成 AI 方向 JD 分析报告")
    assert ai_report.intent == "report"
    assert ai_report.direction == "AI"

    market_report = route_query("帮我分析一下长沙 AI 实习市场")
    assert market_report.intent == "report"
    assert market_report.direction == "AI"


def test_tools_are_bound_to_service(service):
    tools = build_tools(service)
    assert {tool.name for tool in tools} == {
        "search_jd_knowledge",
        "get_job_detail",
        "analyze_job_match",
        "compare_jobs",
        "build_market_report_data",
    }
    search_output = tools[0].invoke({"query": "油猴脚本禁投规则", "top_k": 2})
    assert "[来源: DOC-BOSS油猴脚本说明#" in search_output
    job_output = tools[1].invoke({"job_id": "R23"})
    assert "AI实习生" in job_output and "JD-R23#" in job_output


def test_retrieval_evaluation_metrics(service):
    with_rerank = evaluate(service, use_rerank=True)
    without_rerank = evaluate(service, use_rerank=False)
    assert with_rerank["queries"] == 17
    assert with_rerank["hit_at_3"] >= 0.9
    assert with_rerank["mrr"] >= 0.9
    assert without_rerank["hit_at_3"] >= 0.8
    assert with_rerank["hit_at_3"] >= without_rerank["hit_at_3"]


def test_offline_agent_all_intents(service):
    agent = ReactAgent(service=service, use_llm=False)
    cases = [
        ("AI 方向岗位需要哪些能力？", "qa"),
        ("R23 我还差什么？", "match"),
        ("对比 R23 和 R18", "compare"),
        ("生成长沙数据类实习 JD 分析报告", "report"),
    ]
    for query, expected_intent in cases:
        result = agent.ask(query)
        assert result.intent == expected_intent
        assert result.mode == "offline"
        assert result.answer.strip()
        assert result.sources
        assert result.cited_ids
        assert not result.invalid_citations
        source_ids = {source["id"] for source in result.sources}
        assert set(result.cited_ids).issubset(source_ids)
        assert "参考来源：" in result.answer
        assert any(step["type"] == "tool_call" for step in result.trace)

    compare_result = agent.ask("对比 R23 和 R18")
    assert "共同要求" in compare_result.answer
    assert "AI实习生" in compare_result.answer and "智能体测试实习生" in compare_result.answer

    report_result = agent.ask("生成长沙数据类实习 JD 分析报告")
    assert "岗位样本：**13**" in report_result.answer
    assert "技能需求 Top 5" in report_result.answer


def test_offline_compare_requires_two_job_ids(service):
    agent = ReactAgent(service=service, use_llm=False)
    result = agent.ask("帮我对比一下这两个岗位")
    assert result.intent == "compare"
    assert "两个岗位编号" in result.answer
    assert result.sources == []
