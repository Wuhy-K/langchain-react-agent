"""Offline fallback responder built on deterministic retrieval and analysis tools."""

from agent.analysis import (
    analyze_match_payload,
    compare_jobs_payload,
    market_report_payload,
)
from agent.router import Route
from rag.citations import finalize_answer
from rag.rag_service import RagService


def _markers(source_ids: list[str]) -> str:
    return " ".join(f"[来源: {source_id}]" for source_id in dict.fromkeys(source_ids))


def _error_result(message: str, trace: list[dict]) -> dict:
    return {"answer": message, "sources": [], "cited_ids": [], "invalid_ids": [], "trace": trace}


def _respond_qa(service: RagService, query: str, trace: list[dict]) -> dict:
    result = service.answer_extractive(query, top_k=3)
    trace.append({"type": "tool_call", "name": "search_jd_knowledge", "args": {"query": query, "top_k": 3}})
    trace.append({"type": "tool_result", "name": "search_jd_knowledge", "source_count": len(result["sources"])})
    return {**result, "trace": trace}


def _respond_match(service: RagService, query: str, route: Route, trace: list[dict]) -> dict:
    job_id = route.job_ids[0] if route.job_ids else None
    if not job_id:
        hits = service.search(query, top_k=5)
        trace.append({"type": "tool_call", "name": "search_jd_knowledge", "args": {"query": query, "top_k": 5}})
        trace.append({"type": "tool_result", "name": "search_jd_knowledge", "source_count": len(hits)})
        job_id = next((hit["job_id"] for hit in hits if hit["kind"] == "jd" and hit.get("job_id")), None)
    if not job_id:
        return _error_result("未识别到要分析的岗位，请补充岗位编号（如 R23）。", trace)

    payload = analyze_match_payload(service, job_id)
    trace.append({"type": "tool_call", "name": "analyze_job_match", "args": {"job_id": job_id}})
    if payload.get("error"):
        trace.append({"type": "tool_result", "name": "analyze_job_match", "source_count": 0})
        return _error_result(payload["error"], trace)
    trace.append({"type": "tool_result", "name": "analyze_job_match", "source_count": len(payload["sources"])})

    sources = service.sources_for_ids(payload["sources"])
    lines = [
        f"**{payload['job_id']}「{payload['title']}」匹配分析**",
        "",
        f"- 岗位要求技能（{len(payload['required'])} 项）：{'、'.join(payload['required']) or '未识别到关键词'}",
        f"- 已具备（{len(payload['matched'])} 项）：{'、'.join(payload['matched']) or '暂无'}",
        f"- 待补齐（{len(payload['missing'])} 项）：{'、'.join(payload['missing']) or '暂无'}",
        f"- 关键词覆盖率：**{payload['coverage_pct']}%**",
    ]
    if payload.get("risk_note"):
        lines.append(f"- 风险提示：{payload['risk_note']}")
    lines.extend([
        "",
        "口径说明：基于 29 项技能规则做关键词匹配，代表简历关键词覆盖度，不等同于完整胜任力评估。",
        _markers(payload["sources"][:2]),
    ])
    finalized = finalize_answer("\n".join(lines), sources)
    return {**finalized, "trace": trace}


def _respond_compare(service: RagService, route: Route, trace: list[dict]) -> dict:
    if len(route.job_ids) < 2:
        available = "、".join(service.jobs_by_id.keys())
        return _error_result(
            f"请同时在问题中写出两个岗位编号（如：对比 R23 和 R18）。当前可用编号：{available}。",
            trace,
        )
    job_id_a, job_id_b = route.job_ids[:2]
    payload = compare_jobs_payload(service, job_id_a, job_id_b)
    trace.append({"type": "tool_call", "name": "compare_jobs", "args": {"job_id_a": job_id_a, "job_id_b": job_id_b}})
    if payload.get("error"):
        trace.append({"type": "tool_result", "name": "compare_jobs", "source_count": 0})
        return _error_result(payload["error"], trace)
    trace.append({"type": "tool_result", "name": "compare_jobs", "source_count": len(payload["sources"])})

    job_a, job_b = payload["job_a"], payload["job_b"]
    sources = service.sources_for_ids(payload["sources"])
    lines = [
        f"**{job_a['job_id']}「{job_a['title']}」 vs {job_b['job_id']}「{job_b['title']}」**",
        "",
        f"- 共同要求：{'、'.join(payload['common']) or '无'}",
        f"- 仅 {job_a['job_id']} 要求：{'、'.join(payload['only_a']) or '无'}",
        f"- 仅 {job_b['job_id']} 要求：{'、'.join(payload['only_b']) or '无'}",
        f"- 与个人画像覆盖率：{job_a['job_id']} {job_a['coverage_pct']}%，{job_b['job_id']} {job_b['coverage_pct']}%",
    ]
    risks = [f"{item['job_id']}：{item['attention']}" for item in (job_a, job_b) if item.get("attention")]
    if risks:
        lines.append(f"- 投递前核对：{'；'.join(risks)}")
    sources_a = [chunk.id for chunk in service.get_job_chunks(job_id_a)][:2]
    sources_b = [chunk.id for chunk in service.get_job_chunks(job_id_b)][:2]
    lines.extend(["", _markers(sources_a + sources_b)])
    finalized = finalize_answer("\n".join(lines), sources)
    return {**finalized, "trace": trace}


def _respond_report(service: RagService, route: Route, trace: list[dict]) -> dict:
    direction = route.direction
    payload = market_report_payload(service, direction=direction, top_n=5)
    trace.append({"type": "tool_call", "name": "build_market_report_data", "args": {"direction": direction or "全部", "top_n": 5}})
    if payload.get("error"):
        trace.append({"type": "tool_result", "name": "build_market_report_data", "source_count": 0})
        return _error_result(payload["error"], trace)

    all_source_ids: list[str] = []
    cited_ids: list[str] = []
    scope_label = "全部方向" if payload["scope_direction"] == "全部" else f"{payload['scope_direction']}方向"
    total = payload["total_jobs"]
    attendance = payload["attendance_stats"]

    sample_markers = _markers(payload["sample_sources"][:3])
    cited_ids.extend(payload["sample_sources"][:3])
    all_source_ids.extend(payload["sample_sources"])

    direction_text = "、".join(f"{name} {count} 条" for name, count in payload["direction_counts"].items())
    avg_days = attendance.get("avg_days_per_week")
    avg_months = attendance.get("avg_months")
    lines = [
        f"# 长沙招聘 JD 分析报告（{scope_label}）",
        "",
        "## 一、样本概览",
        "",
        f"- 岗位样本：**{total}** 条真实 JD；方向分布：{direction_text} {sample_markers}",
        f"- 出勤要求：平均每周 {avg_days if avg_days is not None else '未识别'} 天、平均实习 {avg_months if avg_months is not None else '未识别'} 个月",
        "",
        "## 二、技能需求 Top 5",
        "",
        "| 排名 | 技能 | 能力域 | 提及岗位 | 覆盖率 | 证据 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in payload["top_skills"]:
        evidence = _markers(item.get("sources", []))
        lines.append(
            f"| {item['rank']} | {item['skill']} | {item['domain']} | {item['count']} / {total} | {item['coverage_pct']}% | {evidence} |"
        )
        all_source_ids.extend(item.get("sources", []))
        cited_ids.extend(item.get("sources", []))

    lines.extend(["", "## 三、分方向技能重点", ""])
    if payload["direction_skills"]:
        for direction_name, rows in payload["direction_skills"].items():
            pieces = []
            for row in rows:
                marker = _markers(row.get("sources", []))
                pieces.append(f"{row['skill']}（{row['count']} 个岗位，{row['coverage_pct']}%）{marker}")
            lines.append(f"- **{direction_name}**：{'；'.join(pieces)}")
            for row in rows:
                all_source_ids.extend(row.get("sources", []))
                cited_ids.extend(row.get("sources", []))
    else:
        lines.append("- 暂无可分方向统计的样本。")

    lines.extend(["", "## 四、与个人画像最匹配的岗位", ""])
    for item in payload["job_match"][:3]:
        marker = f"[来源: {item['source']}]" if item.get("source") else ""
        missing = "、".join(item["missing"]) or "暂无"
        lines.append(f"- **{item['job_id']}「{item['title']}」**：匹配度 {item['coverage_pct']}%，待补齐：{missing} {marker}")
        if item.get("source"):
            cited_ids.append(item["source"])
            all_source_ids.append(item["source"])

    lines.extend(["", "## 五、待补齐高频技能与行动建议", ""])
    if payload["missing_skills"]:
        missing_text = "、".join(
            f"{item['skill']}（{item['count']} 个岗位）" for item in payload["missing_skills"]
        )
        missing_markers = []
        for item in payload["missing_skills"][:3]:
            missing_markers.extend(item.get("sources", []))
            all_source_ids.extend(item.get("sources", []))
        lines.append(f"- 个人画像相对未覆盖的技能：{missing_text} {_markers(missing_markers[:3])}")
        cited_ids.extend(missing_markers[:3])
    lines.extend([
        "- 投递优先级：优先选择“匹配度高 + 风险提示可接受”的岗位，把寒假全职与开学后远程/每周到岗写进沟通话术。",
        "- 简历动作：围绕 Python/SQL、RAG + Agent 项目补充可量化结果与引用溯源，弱项技能不要堆砌无证据关键词。",
    ])
    if payload["risky_jobs"]:
        risk_text = "；".join(f"{item['job_id']}「{item['title']}」：{item['risk_note']}" for item in payload["risky_jobs"])
        lines.append(f"- 风险核对：{risk_text}")

    lines.extend([
        "",
        "## 六、口径与限制",
        "",
        f"- {payload['data_note']}",
        "- 本报告为离线模式下的确定性统计版本，适合面试演示可复现性；配置 LLM 后会基于同一份统计与引用生成更自然的表述。",
    ])

    sources = service.sources_for_ids(list(dict.fromkeys(all_source_ids)))
    finalized = finalize_answer("\n".join(lines), sources)
    trace.append({"type": "tool_result", "name": "build_market_report_data", "source_count": len(finalized["sources"])})
    return {**finalized, "trace": trace}


def respond_offline(service: RagService, query: str, route: Route) -> dict:
    trace: list[dict] = [{"type": "route", **route.to_dict()}]
    if route.intent == "match":
        return _respond_match(service, query, route, trace)
    if route.intent == "compare":
        return _respond_compare(service, route, trace)
    if route.intent == "report":
        return _respond_report(service, route, trace)
    return _respond_qa(service, query, trace)
