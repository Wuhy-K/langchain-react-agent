"""LangChain tool definitions bound to a RagService instance."""

import json

from langchain_core.tools import tool

from agent.analysis import (
    analyze_match_payload,
    compare_jobs_payload,
    get_job_payload,
    market_report_payload,
)
from rag.rag_service import RagService


def _dump(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_tools(service: RagService) -> list:
    """Create tools with the given knowledge service injected."""

    @tool
    def search_jd_knowledge(query: str, top_k: int = 4) -> str:
        """从招聘 JD 知识库与求职文档中检索相关片段。返回带 [来源: 片段ID] 的资料，是回答 JD、技能要求与求职知识的首选工具。"""
        hits = service.search(query, top_k=top_k)
        if not hits:
            return "NO_RESULTS: 知识库中没有检索到相关片段，请尝试换一个更具体的检索词。"
        return service.format_context(hits)

    @tool
    def get_job_detail(job_id: str) -> str:
        """按岗位编号（如 R23）获取岗位名称、方向、出勤、职责、任职要求和引用来源。"""
        return _dump(get_job_payload(service, job_id))

    @tool
    def analyze_job_match(job_id: str) -> str:
        """按岗位编号分析该岗位技能要求与个人技能画像的匹配度，返回已具备技能、待补齐技能、覆盖率和引用来源。"""
        return _dump(analyze_match_payload(service, job_id))

    @tool
    def compare_jobs(job_id_a: str, job_id_b: str) -> str:
        """对比两个岗位编号（如 R23 与 R18）的共同要求、差异要求和引用来源。"""
        return _dump(compare_jobs_payload(service, job_id_a, job_id_b))

    @tool
    def build_market_report_data(direction: str = "全部", top_n: int = 5) -> str:
        """统计招聘 JD 知识库，生成分析报告所需的结构化数据：技能排行、分方向重点、出勤统计、个人匹配度与风险岗位。用于生成或查询整体分析报告。"""
        return _dump(market_report_payload(service, direction=direction, top_n=top_n))

    return [
        search_jd_knowledge,
        get_job_detail,
        analyze_job_match,
        compare_jobs,
        build_market_report_data,
    ]
