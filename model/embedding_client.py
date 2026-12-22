"""Optional OpenAI-compatible embedding client used for dense retrieval."""

import os
from typing import Optional

import numpy as np
from openai import OpenAI

from utils.logger_handler import logger


class OpenAICompatibleEmbeddingClient:
    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 30):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        response = self.client.embeddings.create(model=self.model, input=texts)
        vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
        return np.asarray(vectors, dtype=np.float32)


def create_embedding_client() -> Optional[OpenAICompatibleEmbeddingClient]:
    """Return an embedding client when env vars are configured, otherwise None."""
    if os.getenv("USE_EMBEDDING", "1") == "0":
        return None
    api_key = (os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        return None
    base_url = (
        os.getenv("EMBEDDING_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip()
    model = (os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small").strip()
    try:
        return OpenAICompatibleEmbeddingClient(api_key=api_key, base_url=base_url, model=model)
    except Exception as exc:
        logger.warning("[embedding] failed to initialize client, using sparse retrieval only: %s", exc)
        return None
