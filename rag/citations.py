"""Citation extraction, validation and source ordering."""

import re

CITATION_RE = re.compile(r"\[来源[:：]\s*([^\]]+?)\s*\]")


def extract_citation_ids(text: str) -> list[str]:
    ids: list[str] = []
    for match in CITATION_RE.finditer(str(text or "")):
        source_id = match.group(1).strip()
        if source_id and source_id not in ids:
            ids.append(source_id)
    return ids


def finalize_answer(answer: str, sources: list[dict], footer_limit: int = 3) -> dict:
    """Remove unknown citation markers, append a source footer, and order cited sources first."""
    source_by_id = {source["id"]: source for source in sources if source.get("id")}
    valid_ids = list(source_by_id)
    valid_set = set(valid_ids)
    invalid_ids = [cid for cid in extract_citation_ids(answer) if cid not in valid_set]

    def _replace(match: re.Match) -> str:
        source_id = match.group(1).strip()
        return match.group(0) if source_id in valid_set else ""

    cleaned = CITATION_RE.sub(_replace, str(answer or "")).strip()
    cited_ids = [cid for cid in extract_citation_ids(cleaned) if cid in valid_set]

    footer_ids = cited_ids or valid_ids[:footer_limit]
    if footer_ids and "参考来源：" not in cleaned:
        footer = "、".join(f"[来源: {cid}]" for cid in footer_ids)
        cleaned = f"{cleaned}\n\n参考来源：{footer}"

    ordered_sources = [source_by_id[cid] for cid in cited_ids if cid in source_by_id]
    for source in sources:
        if source.get("id") in source_by_id and source not in ordered_sources:
            ordered_sources.append(source)

    return {
        "answer": cleaned,
        "cited_ids": cited_ids or footer_ids,
        "invalid_ids": invalid_ids,
        "sources": ordered_sources,
    }
