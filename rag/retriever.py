"""Offline-first hybrid retriever: TF-IDF sparse search, optional dense search, RRF and rule rerank."""

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag.loader import Chunk
from rag.skills import skills_in_text
from utils.config_handler import rag_conf
from utils.logger_handler import logger

JOB_ID_RE = re.compile(r"(?<![A-Za-z0-9])R\d{2}(?![0-9])")


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    sparse_score: float = 0.0
    dense_score: float = 0.0
    boosts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.chunk.to_source(
            score=round(float(self.score), 4),
            sparse_score=round(float(self.sparse_score), 4) if self.sparse_score else None,
            dense_score=round(float(self.dense_score), 4) if self.dense_score else None,
            boosts=list(self.boosts),
        )


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _extract_job_ids(text: str) -> set[str]:
    return {match.upper() for match in JOB_ID_RE.findall(str(text or ""))}


def _direction_hint(text: str) -> str | None:
    query = str(text or "").lower()
    if re.search(r"(?<![a-z0-9])(ai|llm|agent)(?![a-z0-9])|人工智能|大模型|智能体", query):
        return "AI"
    if re.search(r"数据开发|大数据|数仓|etl|hive|spark|flink", query):
        return "数据开发"
    if re.search(r"(?<![a-z0-9])bi(?![a-z0-9])|经营分析|商业分析", query):
        return "BI"
    if "数据分析" in query or "数据类" in query:
        return "数据分析"
    return None


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedding_client=None):
        self.chunks = chunks or []
        self.embedding_client = embedding_client
        self.doc_embeddings: np.ndarray | None = None
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 3),
            sublinear_tf=True,
            min_df=1,
        )
        if self.chunks:
            texts = [chunk.text for chunk in self.chunks]
            self.matrix = self.vectorizer.fit_transform(texts)
            self.chunk_skills = [set(skills_in_text(text)) for text in texts]
            if self.embedding_client is not None:
                try:
                    dense = self.embedding_client.embed(texts)
                    self.doc_embeddings = _normalize_rows(np.asarray(dense, dtype=np.float32))
                except Exception as exc:
                    logger.warning("[retriever] dense index failed, falling back to sparse only: %s", exc)
                    self.embedding_client = None
                    self.doc_embeddings = None
            if self.doc_embeddings is not None and len(self.doc_embeddings) != len(self.chunks):
                logger.warning("[retriever] embedding count mismatch, falling back to sparse only")
                self.embedding_client = None
                self.doc_embeddings = None
        else:
            self.matrix = None
            self.chunk_skills = []

    @property
    def backend(self) -> str:
        return "hybrid" if self.doc_embeddings is not None else "sparse"

    def info(self) -> dict:
        return {"backend": self.backend, "chunk_count": len(self.chunks)}

    def _sparse_scores(self, query: str) -> np.ndarray:
        if self.matrix is None:
            return np.zeros(len(self.chunks), dtype=np.float32)
        query_vec = self.vectorizer.transform([str(query or "")])
        return cosine_similarity(query_vec, self.matrix)[0].astype(np.float32)

    def _dense_scores(self, query: str) -> dict[int, float]:
        if self.doc_embeddings is None or self.embedding_client is None:
            return {}
        try:
            query_vec = np.asarray(self.embedding_client.embed([str(query or "")]), dtype=np.float32)
            query_vec = _normalize_rows(query_vec)
            if query_vec.shape[0] != 1 or query_vec.shape[1] != self.doc_embeddings.shape[1]:
                raise ValueError("query embedding dimension mismatch")
            scores = (self.doc_embeddings @ query_vec[0]).astype(np.float32)
            return {i: float(score) for i, score in enumerate(scores) if score > 0}
        except Exception as exc:
            logger.warning("[retriever] dense query failed, falling back to sparse only: %s", exc)
            self.embedding_client = None
            self.doc_embeddings = None
            return {}

    def _rerank_bonus(self, index: int, query: str, query_job_ids: set[str], query_skills: set[str], direction: str | None) -> tuple[float, list[str]]:
        chunk = self.chunks[index]
        bonus = 0.0
        boosts: list[str] = []

        if chunk.job_id and chunk.job_id in query_job_ids:
            bonus += 0.50
            boosts.append("job_id")

        if chunk.kind == "jd":
            if re.search(r"要求|任职|需要|能力|技能|门槛|条件|学历|专业|经验|证书|工具", query):
                if chunk.section == "任职要求":
                    bonus += 0.06
                    boosts.append("section_requirements")
            if re.search(r"职责|做什么|工作内容|负责|日常", query):
                if chunk.section == "岗位职责":
                    bonus += 0.06
                    boosts.append("section_duties")
            if direction and chunk.direction == direction:
                bonus += 0.05
                boosts.append("direction")
            overlap = query_skills & self.chunk_skills[index]
            if overlap:
                bonus += min(0.09, 0.03 * len(overlap))
                boosts.append("skills")

        return bonus, boosts

    def search(self, query: str, top_k: int | None = None, use_rerank: bool = True) -> list[SearchResult]:
        if not self.chunks or self.matrix is None:
            return []
        top_k = int(top_k or rag_conf["top_k"])
        recall_k = int(rag_conf.get("recall_k", 8))
        rrf_k = int(rag_conf.get("rrf_k", 60))
        query = str(query or "").strip()
        query_job_ids = _extract_job_ids(query)
        query_skills = set(skills_in_text(query))
        direction = _direction_hint(query)

        sparse_array = self._sparse_scores(query)
        dense_map = self._dense_scores(query)

        sparse_positive = {i: float(score) for i, score in enumerate(sparse_array) if score > 0}
        candidates = set(sparse_positive) | set(dense_map)
        candidates |= {
            i for i, chunk in enumerate(self.chunks)
            if chunk.job_id and chunk.job_id in query_job_ids
        }
        if not candidates:
            return []

        if dense_map:
            sparse_ranked = sorted(sparse_positive, key=lambda i: (-sparse_positive[i], i))
            dense_ranked = sorted(dense_map, key=lambda i: (-dense_map[i], i))
            sparse_rank = {idx: rank for rank, idx in enumerate(sparse_ranked, start=1)}
            dense_rank = {idx: rank for rank, idx in enumerate(dense_ranked, start=1)}
            base_scores: dict[int, float] = {}
            for idx in candidates:
                score = 0.0
                if idx in sparse_rank:
                    score += 1.0 / (rrf_k + sparse_rank[idx])
                if idx in dense_rank:
                    score += 1.0 / (rrf_k + dense_rank[idx])
                base_scores[idx] = score
            max_base = max(base_scores.values()) if base_scores else 1.0
            if max_base > 0:
                base_scores = {idx: score / max_base for idx, score in base_scores.items()}
        else:
            base_scores = {idx: max(0.0, sparse_positive.get(idx, 0.0)) for idx in candidates}

        candidate_limit = max(recall_k, top_k)
        ordered_candidates = sorted(base_scores, key=lambda i: (-base_scores[i], self.chunks[i].id))[:candidate_limit]
        if use_rerank:
            reranked: list[tuple[float, int, list[str]]] = []
            for idx in ordered_candidates:
                bonus, boosts = self._rerank_bonus(idx, query, query_job_ids, query_skills, direction)
                reranked.append((base_scores[idx] + bonus, idx, boosts))
            reranked.sort(key=lambda item: (-item[0], self.chunks[item[1]].id))
            ordered_candidates = [idx for _, idx, _ in reranked]
            boost_map = {idx: boosts for _, idx, boosts in reranked}
        else:
            ordered_candidates.sort(key=lambda i: (-base_scores[i], self.chunks[i].id))
            boost_map = {idx: [] for idx in ordered_candidates}

        results: list[SearchResult] = []
        for idx in ordered_candidates[:top_k]:
            final_score = base_scores[idx]
            if use_rerank:
                bonus, _ = self._rerank_bonus(idx, query, query_job_ids, query_skills, direction)
                final_score += bonus
            results.append(SearchResult(
                chunk=self.chunks[idx],
                score=final_score,
                sparse_score=sparse_positive.get(idx, 0.0),
                dense_score=dense_map.get(idx, 0.0),
                boosts=boost_map.get(idx, []),
            ))
        return results
