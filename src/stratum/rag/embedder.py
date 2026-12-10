"""OpenAI-compatible HTTP embeddings adapter (OpenAI, SiliconFlow/BGE-M3, local Ollama)."""

from __future__ import annotations

import os
from collections.abc import Sequence

import httpx

DEFAULT_EMBEDDING_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatEmbedder:
    """
    Thin synchronous HTTP client for the standard `/v1/embeddings` endpoint.
    Works with OpenAI (`text-embedding-3-small`), domestic compatible APIs (`BAAI/bge-m3`),
    and local Ollama (`http://localhost:11434/v1` with `bge-m3` or `nomic-embed-text`).
    """

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        dimensions: int | None = None,
        batch_size: int = 32,
        timeout_sec: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = (
            base_url
            or os.environ.get("EMBEDDING_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_EMBEDDING_BASE_URL
        ).rstrip("/")
        self.dimensions = dimensions
        self.batch_size = max(1, batch_size)
        self.timeout_sec = timeout_sec
        self._injected_client = client

    def _resolve_api_key(self) -> str:
        if self.api_key is not None:
            return self.api_key
        env_key = os.environ.get("EMBEDDING_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if env_key:
            return env_key
        # Local servers like Ollama/vLLM often accept a dummy bearer token
        if "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            return "local"
        raise RuntimeError("Missing EMBEDDING_API_KEY or OPENAI_API_KEY for embeddings endpoint.")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        key = self._resolve_api_key()
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

        owns_client = self._injected_client is None
        http = self._injected_client or httpx.Client(timeout=self.timeout_sec)
        vectors: list[list[float]] = []

        try:
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                payload: dict[str, object] = {
                    "model": self.model,
                    "input": batch,
                }
                if self.dimensions is not None:
                    payload["dimensions"] = self.dimensions

                resp = http.post(url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"Embeddings HTTP {resp.status_code}: {resp.text[:400]}")

                body = resp.json()
                data = body.get("data")
                if not isinstance(data, list) or len(data) != len(batch):
                    raise RuntimeError(f"Unexpected embeddings response shape from {url}")
                ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
                for item in ordered:
                    emb = item.get("embedding")
                    if not isinstance(emb, list):
                        raise RuntimeError("Missing 'embedding' vector in response item")
                    vectors.append([float(x) for x in emb])
        finally:
            if owns_client:
                http.close()

        return vectors
