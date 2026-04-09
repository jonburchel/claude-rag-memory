"""OpenAI embedding generation with persistent HTTP client and LRU cache."""

import hashlib
from collections import OrderedDict

import httpx

from config import Config

# Persistent HTTP client (reuses TCP connections across calls)
_http_client: httpx.AsyncClient | None = None

# LRU embedding cache: hash(text) -> embedding vector
# 256 entries * ~12KB each = ~3MB max memory, covers typical session usage
_CACHE_MAX = 256
_embedding_cache: OrderedDict[str, list[float]] = OrderedDict()


async def _get_http_client(config: Config) -> httpx.AsyncClient:
    """Return a long-lived HTTP client with connection pooling."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=30.0,
            headers={
                "Authorization": f"Bearer {config.openai_api_key}",
                "Content-Type": "application/json",
            },
            limits=httpx.Limits(
                max_connections=10,
                max_keepalive_connections=5,
            ),
        )
    return _http_client


def _cache_key(text: str) -> str:
    """Stable hash key for embedding cache."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_get(text: str) -> list[float] | None:
    key = _cache_key(text)
    if key in _embedding_cache:
        _embedding_cache.move_to_end(key)
        return _embedding_cache[key]
    return None


def _cache_put(text: str, embedding: list[float]) -> None:
    key = _cache_key(text)
    _embedding_cache[key] = embedding
    _embedding_cache.move_to_end(key)
    while len(_embedding_cache) > _CACHE_MAX:
        _embedding_cache.popitem(last=False)


async def get_embedding(text: str, config: Config) -> list[float]:
    """Generate an embedding vector for the given text using OpenAI API.

    Uses an in-memory LRU cache to avoid redundant API calls for
    repeated search queries. Cache hit = instant, no network.

    Args:
        text: The text to embed.
        config: Server configuration containing API key and model settings.

    Returns:
        A list of floats representing the embedding vector.

    Raises:
        RuntimeError: If the API call fails.
    """
    if not config.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY environment variable is not set. "
            "Please set it before using the memory server."
        )

    cached = _cache_get(text)
    if cached is not None:
        return cached

    client = await _get_http_client(config)
    response = await client.post(
        "https://api.openai.com/v1/embeddings",
        json={
            "input": text,
            "model": config.embedding_model,
            "dimensions": config.embedding_dimensions,
        },
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"OpenAI embedding API error ({response.status_code}): "
            f"{response.text}"
        )

    data = response.json()
    embedding = data["data"][0]["embedding"]
    _cache_put(text, embedding)
    return embedding


async def get_embeddings_batch(
    texts: list[str], config: Config
) -> list[list[float]]:
    """Generate embeddings for multiple texts in a single API call.

    Checks cache first; only sends uncached texts to the API.

    Args:
        texts: List of texts to embed.
        config: Server configuration.

    Returns:
        List of embedding vectors in the same order as input texts.
    """
    if not config.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    if not texts:
        return []

    # Check cache for each text
    results: list[list[float] | None] = []
    uncached_indices: list[int] = []
    uncached_texts: list[str] = []

    for i, text in enumerate(texts):
        cached = _cache_get(text)
        results.append(cached)
        if cached is None:
            uncached_indices.append(i)
            uncached_texts.append(text)

    if not uncached_texts:
        return results  # type: ignore  # all cached

    client = await _get_http_client(config)
    response = await client.post(
        "https://api.openai.com/v1/embeddings",
        json={
            "input": uncached_texts,
            "model": config.embedding_model,
            "dimensions": config.embedding_dimensions,
        },
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"OpenAI embedding API error ({response.status_code}): "
            f"{response.text}"
        )

    data = response.json()
    sorted_data = sorted(data["data"], key=lambda x: x["index"])
    new_embeddings = [item["embedding"] for item in sorted_data]

    # Merge back and cache
    for idx, embedding in zip(uncached_indices, new_embeddings):
        results[idx] = embedding
        _cache_put(texts[idx], embedding)

    return results  # type: ignore
