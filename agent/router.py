"""Rule-based intent router that runs before the LLM and selects the prompt style."""

import re
from dataclasses import dataclass

from rag.retriever import JOB_ID_RE

INTENT_LABELS = {
    "qa": "知识库问答",
    "match": "匹配分析",
    "compare": "岗位对比",
    "report": "分析报告",
}

COMPARE_RE = re.compile(r"对比|比较|区别|差异|选哪个|哪个更|怎么选|(?<![a-z])vs\.?(?![a-z])|versus", re.IGNORECASE)
REPORT_RE = re.compile(
    r"(生成|写|输出|做|整理).{0,12}(报告|分析)|分析报告|"
    r"(整体|市场|全量|全部|全部岗位|所有岗位).{0,8}(分析|洞察|趋势|盘点|概览|情况)|"
    r"分析.{0,12}(市场|整体|岗位需求|JD|招聘)|"
    r"技能(排行|排名|分布|统计|覆盖率)|岗位(盘点|分布|汇总|统计)|出勤(统计|分布)|实习时长|求职策略"
)
MATCH_RE = re.compile(r"匹配|差距|还差|缺什么|欠缺|适不适合|适合我|能不能投|能投吗|可以投|胜任|补齐|优势|劣势|短板")
DIRECTION_PATTERNS = [
    ("数据开发", re.compile(r"数据开发|大数据|数仓|ETL|Hive|Spark|Flink", re.IGNORECASE)),
    ("数据分析", re.compile(r"数据分析")),
    ("BI", re.compile(r"(?<![A-Za-z])BI(?![A-Za-z])|经营分析|商业分析", re.IGNORECASE)),
    ("AI", re.compile(r"(?<![A-Za-z])(AI|LLM|Agent)(?![A-Za-z])|人工智能|大模型|智能体", re.IGNORECASE)),
]


@dataclass(frozen=True)
class Route:
    intent: str
    direction: str | None = None
    job_ids: tuple[str, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "intent_label": INTENT_LABELS.get(self.intent, self.intent),
            "direction": self.direction,
            "job_ids": list(self.job_ids),
            "reason": self.reason,
        }


def extract_direction(query: str) -> str | None:
    for direction, pattern in DIRECTION_PATTERNS:
        if pattern.search(str(query or "")):
            return direction
    return None


def route_query(query: str, available_job_ids: set[str] | None = None) -> Route:
    text = str(query or "").strip()
    found_ids: list[str] = []
    for job_id in JOB_ID_RE.findall(text.upper()):
        if available_job_ids is not None and job_id not in available_job_ids:
            continue
        if job_id not in found_ids:
            found_ids.append(job_id)

    if COMPARE_RE.search(text):
        intent, reason = "compare", "matched comparison keywords"
    elif REPORT_RE.search(text):
        intent, reason = "report", "matched report/statistics keywords"
    elif MATCH_RE.search(text):
        intent, reason = "match", "matched match/gap keywords"
    else:
        intent, reason = "qa", "default knowledge-base QA"

    direction = extract_direction(text) if intent in {"report", "match", "compare"} else None
    return Route(intent=intent, direction=direction, job_ids=tuple(found_ids), reason=reason)
