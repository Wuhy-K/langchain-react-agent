"""JD knowledge service: loading, retrieval, citations, extraction fallback and job lookup."""

from collections import Counter
from functools import lru_cache

from model.embedding_client import create_embedding_client
from rag.citations import finalize_answer
from rag.loader import Chunk, job_full_text, load_chunks, load_jobs
from rag.retriever import JOB_ID_RE, HybridRetriever
from rag.skills import SKILL_RULES
from utils.config_handler import rag_conf


class RagService:
    def __init__(self, chunks: list[Chunk] | None = None, jobs: list[dict] | None = None,
                 embedding_client=None, use_embedding: bool = True):
        self.jobs = jobs if jobs is not None else load_jobs()
        self.jobs_by_id = {job["id"]: job for job in self.jobs}
        self.chunks = chunks if chunks is not None else load_chunks(self.jobs)
        self.chunks_by_id = {chunk.id: chunk for chunk in self.chunks}
        if embedding_client is None and use_embedding and rag_conf.get("use_dense_if_available", True):
            embedding_client = create_embedding_client()
        self.retriever = HybridRetriever(self.chunks, embedding_client)

    def stats(self) -> dict:
        directions = Counter(job["direction"] for job in self.jobs if job.get("direction"))
        doc_count = len({chunk.source_file for chunk in self.chunks if chunk.kind == "doc"})
        return {
            "jobs": len(self.jobs),
            "chunks": len(self.chunks),
            "documents": doc_count,
            "skills": len(SKILL_RULES),
            "directions": dict(directions),
            "retrieval_backend": self.retriever.backend,
        }

    def search(self, query: str, top_k: int | None = None, use_rerank: bool = True) -> list[dict]:
        results = self.retriever.search(query, top_k=top_k, use_rerank=use_rerank)
        return [result.to_dict() for result in results]

    def normalize_job_id(self, job_id: str) -> str | None:
        match = JOB_ID_RE.search(str(job_id or "").upper())
        if not match:
            return None
        normalized = match.group(0).upper()
        return normalized if normalized in self.jobs_by_id else None

    def get_job(self, job_id: str) -> dict | None:
        normalized = self.normalize_job_id(job_id)
        if not normalized:
            return None
        return dict(self.jobs_by_id[normalized])

    def get_job_chunks(self, job_id: str) -> list[Chunk]:
        normalized = self.normalize_job_id(job_id)
        if not normalized:
            return []
        return [chunk for chunk in self.chunks if chunk.kind == "jd" and chunk.job_id == normalized]

    def job_sources(self, job_id: str) -> list[dict]:
        return [chunk.to_source() for chunk in self.get_job_chunks(job_id)]

    def sources_for_ids(self, ids: list[str], score_map: dict[str, dict] | None = None) -> list[dict]:
        sources: list[dict] = []
        score_map = score_map or {}
        for source_id in ids:
            chunk = self.chunks_by_id.get(source_id)
            if not chunk:
                continue
            extra = {}
            if source_id in score_map:
                extra = {
                    "score": score_map[source_id].get("score"),
                    "sparse_score": score_map[source_id].get("sparse_score"),
                    "dense_score": score_map[source_id].get("dense_score"),
                    "boosts": score_map[source_id].get("boosts", []),
                }
            sources.append(chunk.to_source(**extra))
        return sources

    def format_context(self, results: list[dict]) -> str:
        blocks = ["以下是知识库检索结果。引用时必须原样使用片段 ID，格式为 [来源: 片段ID]。"]
        for result in results:
            if result.get("kind") == "jd":
                header = f"[来源: {result['id']}] 岗位 {result['job_id']}「{result['title']}」· {result.get('section', '')}"
            else:
                header = f"[来源: {result['id']}] 文档《{result['title']}》"
            blocks.append(f"{header}\n{result['text']}")
        return "\n\n".join(blocks)

    def answer_extractive(self, query: str, top_k: int = 3) -> dict:
        hits = self.search(query, top_k=top_k)
        if not hits:
            return {
                "answer": "知识库中未检索到与问题直接相关的资料，建议补充 JD 或换一种问法。",
                "sources": [],
                "cited_ids": [],
                "invalid_ids": [],
            }
        lines = [
            "**离线抽取式回答（未配置大模型）**",
            "",
            "根据检索到的资料，与问题最相关的内容如下：",
            "",
        ]
        for index, hit in enumerate(hits, start=1):
            snippet = hit["text"].replace("\n", " ")
            if len(snippet) > 220:
                snippet = snippet[:220] + "…"
            label = f"岗位 {hit['job_id']}「{hit['title']}」· {hit.get('section', '')}" if hit["kind"] == "jd" else f"文档《{hit['title']}》"
            lines.append(f"{index}. **{label}**：{snippet} [来源: {hit['id']}]")
        lines.extend(["", "以上为检索片段摘录，未做生成式改写；配置 LLM 后可获得归纳回答。"])
        finalized = finalize_answer("\n".join(lines), hits)
        return finalized


@lru_cache(maxsize=1)
def get_rag_service() -> RagService:
    return RagService()


def build_combined_job_text(service: RagService, job_id: str) -> str:
    job = service.get_job(job_id)
    return job_full_text(job) if job else ""
