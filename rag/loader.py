"""Load personal JD data and knowledge documents into citation-ready chunks."""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from utils.config_handler import rag_conf
from utils.path_tool import get_abs_path


@dataclass
class Chunk:
    id: str
    text: str
    kind: str
    title: str
    source_file: str
    section: str = ""
    job_id: str = ""
    direction: str = ""
    attendance: str = ""
    education: str = ""
    metadata: dict = field(default_factory=dict)

    def to_source(self, **extra) -> dict:
        data = {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "source_file": self.source_file,
            "section": self.section,
            "job_id": self.job_id,
            "direction": self.direction,
            "attendance": self.attendance,
            "education": self.education,
            "text": self.text,
            "score": None,
            "sparse_score": None,
            "dense_score": None,
            "boosts": [],
        }
        data.update(extra)
        return data


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split Chinese text near sentence boundaries with a character overlap."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    boundaries = "。！？；.!?;\n"
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            window = cleaned[start:end]
            cut = max(window.rfind(mark) for mark in boundaries)
            if cut >= chunk_size // 2:
                end = start + cut + 1
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def load_jobs(path: str | Path | None = None) -> list[dict]:
    csv_path = Path(path) if path else Path(get_abs_path(rag_conf["jobs_path"]))
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            job_id = (row.get("id") or "").strip().upper()
            if not job_id:
                continue
            rows.append({
                "id": job_id,
                "direction": (row.get("direction") or "").strip(),
                "title": (row.get("title") or "").strip(),
                "attendance": (row.get("attendance") or "").strip(),
                "education": (row.get("education") or "").strip(),
                "responsibilities": (row.get("responsibilities") or "").strip(),
                "requirements": (row.get("requirements") or "").strip(),
                "risk_note": (row.get("risk_note") or "").strip(),
                "collected_at": (row.get("collected_at") or "").strip(),
                "source": (row.get("source") or "").strip(),
            })
        return rows


def job_full_text(job: dict) -> str:
    return "\n".join([
        job.get("title", ""),
        job.get("responsibilities", ""),
        job.get("requirements", ""),
    ])


def _job_header(job: dict) -> str:
    lines = [
        f"【岗位】{job['id']} {job['title']}（{job['direction']}方向）",
        f"【出勤/学历】{job['attendance']}｜{job['education']}",
    ]
    if job.get("risk_note"):
        lines.append(f"【风险提示】{job['risk_note']}")
    return "\n".join(lines)


def _chunk_job(job: dict, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    header = _job_header(job)
    body_limit = max(120, chunk_size - len(header) - 8)
    chunks: list[Chunk] = []
    index = 1
    for section, field_name in (("岗位职责", "responsibilities"), ("任职要求", "requirements")):
        body = job.get(field_name, "")
        if not body:
            continue
        for part in split_text(body, body_limit, chunk_overlap):
            chunks.append(Chunk(
                id=f"JD-{job['id']}#{index}",
                text=f"{header}\n【{section}】{part}",
                kind="jd",
                title=job["title"],
                source_file="data/jobs.csv",
                section=section,
                job_id=job["id"],
                direction=job["direction"],
                attendance=job["attendance"],
                education=job["education"],
                metadata={"risk_note": job.get("risk_note", "")},
            ))
            index += 1
    return chunks


def _chunk_documents(knowledge_dir: Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    if not knowledge_dir.exists():
        return chunks
    allowed_suffixes = {".md", ".txt"}
    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed_suffixes:
            continue
        content = path.read_text(encoding="utf-8-sig")
        title = path.stem
        prefix = f"【文档】{title}\n"
        body_limit = max(120, chunk_size - len(prefix))
        for index, part in enumerate(split_text(content, body_limit, chunk_overlap), start=1):
            chunks.append(Chunk(
                id=f"DOC-{title}#{index}",
                text=f"{prefix}{part}",
                kind="doc",
                title=title,
                source_file=str(path.relative_to(Path(get_abs_path(rag_conf["data_path"])))),
            ))
    return chunks


def load_chunks(
    jobs: list[dict] | None = None,
    knowledge_dir: str | Path | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    jobs = jobs if jobs is not None else load_jobs()
    knowledge_path = Path(knowledge_dir) if knowledge_dir else Path(get_abs_path(rag_conf["knowledge_path"]))
    size = int(chunk_size or rag_conf["chunk_size"])
    overlap = int(chunk_overlap if chunk_overlap is not None else rag_conf["chunk_overlap"])

    chunks: list[Chunk] = []
    for job in jobs:
        chunks.extend(_chunk_job(job, size, overlap))
    chunks.extend(_chunk_documents(knowledge_path, size, overlap))
    return chunks
