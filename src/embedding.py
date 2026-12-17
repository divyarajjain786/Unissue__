"""Client for BharatGen Param 2 Embedding.

Follows the competition endpoint and request format:
    POST https://api-3cf4b59f.bharatgen.com/v1/embeddings
    Authorization: Bearer <PARAM_API_KEY>
    {"model": "param2-embedding", "input": "text to embed"}

Uses Param 2 Embedding only. No other AI models are called or loaded.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Callable, Sequence

import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_API_URL = "https://api-3cf4b59f.bharatgen.com/v1/embeddings"
DEFAULT_MODEL = "param2-embedding"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class Param2EmbeddingClient:
    """Thread-safe Param 2 client with caching, retries, and call telemetry."""

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        timeout: int = 60,
        max_retries: int = 3,
    ) -> None:
        self.api_url = (api_url or os.getenv("PARAM2_API_URL") or DEFAULT_API_URL).strip()
        self.api_key = (
            api_key
            or os.getenv("PARAM_API_KEY")
            or os.getenv("PARAM2_API_KEY")
            or os.getenv("BHARATGEN_API_KEY")
            or ""
        ).strip()
        self.model = (model or DEFAULT_MODEL).strip()
        self.timeout = timeout
        self.max_retries = max(0, max_retries)

        if not self.api_key:
            raise ValueError(
                "Param 2 API key not found. Add PARAM_API_KEY=your_key to your .env file."
            )
        if not self.api_url.startswith(("https://", "http://")):
            raise ValueError("PARAM2_API_URL must be a valid HTTP or HTTPS URL.")

        self._lock = threading.Lock()
        self._local = threading.local()
        self._cache: dict[str, list[float]] = {}
        self.api_calls: int = 0
        self.cache_hits: int = 0
        self.last_latency_ms: float | None = None

    def _get_session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def embed_with_meta(self, text: str) -> tuple[list[float], bool]:
        """Return (embedding_vector, from_cache)."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text to embed cannot be empty.")

        cleaned = text.strip()
        with self._lock:
            cached = self._cache.get(cleaned)
            if cached is not None:
                self.cache_hits += 1
                return cached, True

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": cleaned}
        session = self._get_session()

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                response = session.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(0.6 * (2**attempt))
                    continue

                response.raise_for_status()
                result = response.json()
                latency_ms = (time.perf_counter() - start) * 1000.0
                break
            except requests.HTTPError as exc:
                detail = exc.response.text[:400] if exc.response is not None else str(exc)
                last_error = RuntimeError(f"Param 2 API returned an HTTP error: {detail}")
                break
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = RuntimeError(f"Could not reach the Param 2 API: {exc}")
                if attempt < self.max_retries:
                    time.sleep(0.6 * (2**attempt))
                    continue
                break
            except requests.RequestException as exc:
                last_error = RuntimeError(f"Could not reach the Param 2 API: {exc}")
                break
            except ValueError as exc:
                last_error = RuntimeError("Param 2 API returned invalid JSON.")
                break
        else:
            latency_ms = 0.0

        if last_error is not None:
            raise last_error

        try:
            raw_vector = result["data"][0]["embedding"]
            embedding = [float(value) for value in raw_vector]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "Unexpected Param 2 response. Expected data[0].embedding."
            ) from exc

        if not embedding or not all(math.isfinite(value) for value in embedding):
            raise RuntimeError("Param 2 returned an empty or non-finite embedding vector.")

        with self._lock:
            self._cache[cleaned] = embedding
            self.api_calls += 1
            self.last_latency_ms = latency_ms

        return embedding, False

    def embed(self, text: str) -> list[float]:
        """Return one embedding vector; repeated strings reuse cache."""
        vector, _ = self.embed_with_meta(text)
        return vector

    def embed_query(self, text: str) -> list[float]:
        """Embed a preprocessed citizen complaint."""
        return self.embed(text)

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """Embed reference texts one per request to match the competition API example."""
        vectors: list[list[float]] = []
        total = len(texts)
        for index, text in enumerate(texts, start=1):
            vectors.append(self.embed(text))
            if progress_callback is not None:
                progress_callback(index, total)
        return vectors

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "api_calls": self.api_calls,
                "cache_hits": self.cache_hits,
                "cached_texts": len(self._cache),
                "last_latency_ms": self.last_latency_ms,
                "model": self.model,
            }

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()


def cosine(first: Sequence[float], second: Sequence[float]) -> float:
    """Cosine similarity between two embedding vectors, clamped to [-1, 1]."""
    if len(first) != len(second):
        raise ValueError(
            "Embedding dimensions do not match. Reset and re-import the reference dataset."
        )
    dot = sum(a * b for a, b in zip(first, second))
    first_norm = math.sqrt(sum(value * value for value in first))
    second_norm = math.sqrt(sum(value * value for value in second))
    if first_norm == 0.0 or second_norm == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (first_norm * second_norm)))


if __name__ == "__main__":
    client = Param2EmbeddingClient()
    vector = client.embed("Namaste from Param Embedding")
    print("Param 2 connection successful.")
    print("Vector length (dimensions):", len(vector))
    print("First 8 numbers:", [round(value, 4) for value in vector[:8]])