"""Deterministic analysis payloads shared by LangChain tools and offline fallback."""

import re
from collections import Counter, defaultdict

from rag.loader import job_full_text
from rag.rag_service import RagService
from rag.skills import SKILL_RULES, compare_skills, gap_analysis, skill_domain, skills_in_text
from utils.prompt_loader import load_profile

SKILL_ORDER = {name: index for index, (name, _, _) in enumerate(SKILL_RULES)}


def normalize_direction(direction: str | None) -> str | None:
    text = str(direction or "").strip()
    if not text or text.lower() in {"all", "none", "全部", "整体"}:
        return None
    upper = text.upper()
    if "数据开发" in text or "大数据" in text or "数仓" in text or any(k in upper for k in ("ETL", "HIVE", "SPARK", "FLINK")):
        return "数据开发"
    if upper == "BI" or "经营分析" in text or "商业分析" in text:
        return "BI"
    if upper == "AI" or "人工智能" in text or "大模型" in text or "智能体" in text:
        return "AI"
    if "数据分析" in text:
        return "数据分析"
    for known in ("数据分析", "数据开发", "BI", "AI"):
        if text == known:
            return known
    return None


def _job_chunk_ids(service: RagService, job_id: str) -> list[str]:
    return [chunk.id for chunk in service.get_job_chunks(job_id)]


def _first_chunk_id(service: RagService, job_id: str) -> str | None:
    chunks = service.get_job_chunks(job_id)
    return chunks[0].id if chunks else None


def _available_job_ids(service: RagService) -> str:
    return "、".join(service.jobs_by_id.keys())


def get_job_payload(service: RagService, job_id: str) -> dict:
    job = service.get_job(job_id)
    if not job:
        return {"error": f"未找到岗位 {job_id}，可用岗位编号：{_available_job_ids(service)}"}
    sources = _job_chunk_ids(service, job["id"])
    return {
        "job_id": job["id"],
        "title": job["title"],
        "direction": job["direction"],
        "attendance": job["attendance"],
        "education": job["education"],
        "responsibilities": job["responsibilities"],
        "requirements": job["requirements"],
        "risk_note": job["risk_note"],
        "sources": sources,
    }


def analyze_match_payload(service: RagService, job_id: str, profile: list[str] | None = None) -> dict:
    job = service.get_job(job_id)
    if not job:
        return {"error": f"未找到岗位 {job_id}，可用岗位编号：{_available_job_ids(service)}"}
    profile_skills = list(profile or load_profile())
    gap = gap_analysis(job_full_text(job), profile_skills)
    return {
        "job_id": job["id"],
        "title": job["title"],
        "direction": job["direction"],
        "attendance": job["attendance"],
        "risk_note": job["risk_note"],
        "coverage_pct": gap["coverage_pct"],
        "required": gap["required"],
        "matched": gap["matched"],
        "missing": gap["missing"],
        "profile_skills": profile_skills,
        "sources": _job_chunk_ids(service, job["id"]),
        "method": "keyword_rule_match",
    }


def compare_jobs_payload(service: RagService, job_id_a: str, job_id_b: str,
                         profile: list[str] | None = None) -> dict:
    job_a = service.get_job(job_id_a)
    job_b = service.get_job(job_id_b)
    if not job_a or not job_b:
        return {"error": f"未找到对比岗位，可用岗位编号：{_available_job_ids(service)}"}
    diff = compare_skills(job_full_text(job_a), job_full_text(job_b))
    profile_skills = list(profile or load_profile())
    gap_a = gap_analysis(job_full_text(job_a), profile_skills)
    gap_b = gap_analysis(job_full_text(job_b), profile_skills)
    return {
        "job_a": {
            "job_id": job_a["id"],
            "title": job_a["title"],
            "direction": job_a["direction"],
            "coverage_pct": gap_a["coverage_pct"],
            "attention": job_a["risk_note"],
        },
        "job_b": {
            "job_id": job_b["id"],
            "title": job_b["title"],
            "direction": job_b["direction"],
            "coverage_pct": gap_b["coverage_pct"],
            "attention": job_b["risk_note"],
        },
        "common": diff["common"],
        "only_a": diff["only_a"],
        "only_b": diff["only_b"],
        "sources": _job_chunk_ids(service, job_a["id"]) + _job_chunk_ids(service, job_b["id"]),
    }


def _parse_attendance(jobs: list[dict]) -> dict:
    days: list[int] = []
    months: list[int] = []
    for job in jobs:
        text = job.get("attendance", "")
        day_match = re.search(r"(\d)\s*天/周", text)
        month_match = re.search(r"(\d+)\s*个月", text)
        if day_match:
            days.append(int(day_match.group(1)))
        if month_match:
            months.append(int(month_match.group(1)))
    return {
        "day_distribution": dict(sorted(Counter(days).items())),
        "month_distribution": dict(sorted(Counter(months).items())),
        "avg_days_per_week": round(sum(days) / len(days), 1) if days else None,
        "avg_months": round(sum(months) / len(months), 1) if months else None,
        "items": [
            {"job_id": job["id"], "title": job["title"], "attendance": job["attendance"]}
            for job in jobs
        ],
    }


def market_report_payload(service: RagService, direction: str | None = None,
                          top_n: int = 5, profile: list[str] | None = None) -> dict:
    raw_direction = str(direction or "").strip()
    resolved_direction = normalize_direction(raw_direction)
    if raw_direction and raw_direction.lower() not in {"all", "全部", "整体"} and not resolved_direction:
        return {"error": f"未识别的方向「{raw_direction}」，可选方向：数据分析、数据开发、BI、AI 或全部"}

    jobs = [
        job for job in service.jobs
        if resolved_direction is None or job["direction"] == resolved_direction
    ]
    if not jobs:
        return {"error": "该方向下没有可用 JD 样本，请尝试其他方向"}

    profile_skills = list(profile or load_profile())
    skill_counts: Counter = Counter()
    skill_jobs: dict[str, list[str]] = defaultdict(list)
    direction_counts: Counter = Counter(job["direction"] for job in jobs)
    direction_skill_counts: dict[str, Counter] = {d: Counter() for d in direction_counts}
    job_match: list[dict] = []
    missing_counts: Counter = Counter()
    missing_jobs: dict[str, list[str]] = defaultdict(list)
    risky_jobs: list[dict] = []
    job_index: list[dict] = []
    chunk_lookup: dict[str, list[str]] = {}

    for job in jobs:
        chunk_lookup[job["id"]] = _job_chunk_ids(service, job["id"])
        first_source = chunk_lookup[job["id"]][0] if chunk_lookup[job["id"]] else None
        text = job_full_text(job)
        matched_skills = skills_in_text(text)
        for skill in matched_skills:
            skill_counts[skill] += 1
            skill_jobs[skill].append(job["id"])
            direction_skill_counts[job["direction"]][skill] += 1

        gap = gap_analysis(text, profile_skills)
        for skill in gap["missing"]:
            missing_counts[skill] += 1
            missing_jobs[skill].append(job["id"])
        job_match.append({
            "job_id": job["id"],
            "title": job["title"],
            "direction": job["direction"],
            "coverage_pct": gap["coverage_pct"],
            "matched": gap["matched"],
            "missing": gap["missing"],
            "source": first_source,
        })
        job_index.append({
            "job_id": job["id"],
            "title": job["title"],
            "direction": job["direction"],
            "attendance": job["attendance"],
            "education": job["education"],
            "source": first_source,
        })
        if job.get("risk_note"):
            risky_jobs.append({"job_id": job["id"], "title": job["title"], "risk_note": job["risk_note"]})

    top_skills = []
    ranked = sorted(skill_counts.items(), key=lambda item: (-item[1], SKILL_ORDER.get(item[0], 999)))
    for rank, (skill, count) in enumerate(ranked[:top_n], start=1):
        evidence_sources = []
        for job_id in skill_jobs[skill][:2]:
            first = _first_chunk_id(service, job_id)
            if first:
                evidence_sources.append(first)
        top_skills.append({
            "rank": rank,
            "skill": skill,
            "domain": skill_domain(skill),
            "count": count,
            "coverage_pct": round(100.0 * count / len(jobs), 1),
            "jobs": skill_jobs[skill],
            "sources": evidence_sources,
        })

    direction_skills: dict[str, list[dict]] = {}
    for direction_name, counter in direction_skill_counts.items():
        total = direction_counts[direction_name]
        rows = []
        ranked_dir = sorted(counter.items(), key=lambda item: (-item[1], SKILL_ORDER.get(item[0], 999)))
        for skill, count in ranked_dir[:3]:
            dir_jobs = [job["id"] for job in jobs if job["direction"] == direction_name and skill in skills_in_text(job_full_text(job))]
            dir_sources = [src for src in (_first_chunk_id(service, jid) for jid in dir_jobs[:1]) if src]
            rows.append({
                "skill": skill,
                "count": count,
                "coverage_pct": round(100.0 * count / total, 1) if total else 0.0,
                "sources": dir_sources,
            })
        direction_skills[direction_name] = rows

    missing_skills = []
    ranked_missing = sorted(missing_counts.items(), key=lambda item: (-item[1], SKILL_ORDER.get(item[0], 999)))
    for skill, count in ranked_missing[:5]:
        sources = []
        for job_id in missing_jobs[skill][:2]:
            first = _first_chunk_id(service, job_id)
            if first:
                sources.append(first)
        missing_skills.append({
            "skill": skill,
            "count": count,
            "coverage_pct": round(100.0 * count / len(jobs), 1),
            "jobs": missing_jobs[skill],
            "sources": sources,
        })

    job_match.sort(key=lambda item: (-item["coverage_pct"], item["job_id"]))
    sample_sources = [item["source"] for item in job_index if item.get("source")]

    return {
        "scope_direction": resolved_direction or "全部",
        "total_jobs": len(jobs),
        "direction_counts": dict(direction_counts),
        "attendance_stats": _parse_attendance(jobs),
        "top_skills": top_skills,
        "direction_skills": direction_skills,
        "missing_skills": missing_skills,
        "job_match": job_match,
        "risky_jobs": risky_jobs,
        "job_index": job_index,
        "sample_sources": sample_sources,
        "data_note": "样本为 2026-12-20 采集的 13 条真实 JD 快照；技能为关键词规则匹配，覆盖率不等于录用概率。",
    }
