"""Skill extraction rules and lightweight JD/profile matching."""

import re

from utils.prompt_loader import load_profile

# (skill name, domain, regex pattern). Rules are shared by retrieval rerank and analysis tools.
SKILL_RULES = [
    ("SQL", "数据工具", r"\bSQL\b|结构化查询"),
    ("Excel", "数据工具", r"\bExcel\b|数据透视表|VLOOKUP"),
    ("MySQL / 关系型数据库", "数据工具", r"MySQL|PostgreSQL|Oracle|关系型数据库|数据库基础|数据库基本概念"),
    ("Python（含 Pandas）", "编程语言", r"Python|Pandas|NumPy"),
    ("报表 / 看板 / 可视化", "可视化表达", r"可视化|看板|仪表盘|报表|大屏|图表"),
    ("Power BI / Tableau / 帆软", "可视化表达", r"Power\s*BI|Tableau|帆软|FineBI|FineReport|Superset|Quick\s*BI|BI\s*工具"),
    ("数据清洗", "数据处理", r"数据清洗|清洗|预处理"),
    ("指标体系 / 经营分析", "分析能力", r"指标体系|指标定义|指标口径|口径|核心指标|经营指标|指标监控|指标拆解|指标分析|监控体系|经营分析"),
    ("分析报告 / 业务分析", "分析能力", r"分析报告|专项分析|业务分析|专题分析|专题报告|分析结论|归因分析|撰写.{0,8}报告"),
    ("留存 / 漏斗 / 转化", "分析能力", r"留存|漏斗|转化|用户增长|拉新|GMV|ROI|复购"),
    ("统计学基础", "分析能力", r"统计学|概率论|假设检验|显著性|实验设计|回归分析|统计方法|统计基础"),
    ("数据仓库 / ETL", "数仓与工程", r"数据仓库|数仓|ETL|数据集成|数据加工|数据链路|宽表|ODS|DWD|ADS"),
    ("Hive / Spark / Hadoop", "数仓与工程", r"Hive|Spark|Hadoop|HDFS|MapReduce"),
    ("Airflow / 调度", "数仓与工程", r"Airflow|DolphinScheduler|Azkaban|调度"),
    ("Linux / Shell", "工程基础", r"Linux|Shell|Bash|命令行"),
    ("用户画像 / 标签", "分析能力", r"用户画像|标签|分层|RFM|人群"),
    ("A/B 测试", "分析能力", r"A/B|AB\s*测试|AB\s*实验"),
    ("数据治理 / 数据质量", "数仓与工程", r"数据治理|数据质量|元数据|数据标准|数据资产|质量稽核|资产编目"),
    ("数据建模（维度建模）", "数仓与工程", r"维度建模|星型模型|数仓建模|数据建模|ER\s*模型"),
    ("Kafka / Flink 实时", "数仓与工程", r"Kafka|Flink|实时计算|实时数仓|时序数据"),
    ("Docker / Git", "工程基础", r"Docker|Git|Kubernetes|K8s"),
    ("Java / Scala", "编程语言", r"\bJava\b|\bScala\b"),
    ("埋点 / 数据采集", "数据处理", r"埋点|数据采集|日志采集|日志数据|爬虫"),
    ("竞品分析", "分析能力", r"竞品|行业研究|市场分析"),
    ("机器学习 / 算法", "进阶技能", r"机器学习|深度学习|算法模型|特征工程|推荐算法|NLP"),
    ("AI 项目经验（RAG / Agent）", "AI 能力", r"AI\s*项目|人工智能项目|大模型项目|AIGC\s*项目|AI\s*应用开发|智能体开发|\bRAG\b|检索增强|Agent|智能体|LangChain|向量数据库|微调|Fine-?tun"),
    ("AI 工具使用（AIGC / Prompt）", "AI 能力", r"AI\s*工具|AIGC|AI\s*辅助|Prompt|提示词|Cursor|Copilot|ChatGPT|DeepSeek|Kimi|豆包|通义|文心|Midjourney"),
    ("AI 平台 / 竞赛学习", "AI 能力", r"AI\s*平台|大模型平台|机器学习平台|AI\s*开放平台|ModelArts|\bPAI\b|百炼|千帆|Hugging\s*Face|ModelScope|魔搭|Kaggle|天池"),
    ("Agent / Vibe Coding", "AI 能力", r"\bAgent\b|智能体|Vibe\s*Coding|VibeCoding|AI\s*编程|AI\s*Coding|氛围编程|Claude\s*Code|Codex"),
]

_COMPILED_RULES = [
    (name, domain, re.compile(pattern, re.IGNORECASE))
    for name, domain, pattern in SKILL_RULES
]
_DOMAIN_BY_SKILL = {name: domain for name, domain, _ in SKILL_RULES}


def skills_in_text(text: str) -> list[str]:
    """Return matched skill names in rule order without duplicates."""
    body = str(text or "")
    return [name for name, _, regex in _COMPILED_RULES if regex.search(body)]


def skill_domain(skill: str) -> str:
    return _DOMAIN_BY_SKILL.get(skill, "其他")


def gap_analysis(text: str, profile: list[str] | None = None) -> dict:
    profile_set = set(profile or load_profile())
    required = skills_in_text(text)
    matched = [skill for skill in required if skill in profile_set]
    missing = [skill for skill in required if skill not in profile_set]
    coverage = round(100.0 * len(matched) / len(required), 1) if required else 0.0
    return {
        "required": required,
        "matched": matched,
        "missing": missing,
        "coverage_pct": coverage,
    }


def compare_skills(text_a: str, text_b: str) -> dict:
    skills_a = skills_in_text(text_a)
    skills_b = skills_in_text(text_b)
    set_a, set_b = set(skills_a), set(skills_b)
    return {
        "common": [skill for skill in skills_a if skill in set_b],
        "only_a": [skill for skill in skills_a if skill not in set_b],
        "only_b": [skill for skill in skills_b if skill not in set_a],
    }
