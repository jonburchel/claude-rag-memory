"""Local embedding engine for Memory MCP Server v2.

Uses sentence-transformers for fully local, zero-API-key embeddings.
Model is lazy-loaded on first use so the server starts fast.
Includes an LRU cache (thread-safe, SHA256-keyed) to avoid redundant work.
"""

import asyncio
import hashlib
import logging
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from config import Config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level state (lazy-loaded, shared across calls)
# ---------------------------------------------------------------------------

_model: "SentenceTransformer | None" = None
_model_name: str | None = None
_model_lock = threading.Lock()

_cache: OrderedDict[str, list[float]] = OrderedDict()
_cache_lock = threading.Lock()
_cache_max_size: int = 512

_cache_hits: int = 0
_cache_misses: int = 0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_model(config: Config) -> "SentenceTransformer":
    """Return the shared model instance, loading it on first call."""
    global _model, _model_name

    if _model is not None and _model_name == config.embedding_model:
        return _model

    with _model_lock:
        # Double-check after acquiring lock
        if _model is not None and _model_name == config.embedding_model:
            return _model

        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model '%s' ...", config.embedding_model)
        _model = SentenceTransformer(config.embedding_model)
        _model_name = config.embedding_model
        logger.info(
            "Model '%s' loaded (%d dimensions)",
            config.embedding_model,
            config.embedding_dimensions,
        )
        return _model


def _cache_key(text: str) -> str:
    """Deterministic SHA-256 key for a text string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> list[float] | None:
    """Thread-safe cache lookup with LRU promotion."""
    global _cache_hits, _cache_misses

    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            _cache_hits += 1
            return _cache[key]
        _cache_misses += 1
        return None


def _cache_put(key: str, embedding: list[float]) -> None:
    """Thread-safe cache insert with eviction."""
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            _cache[key] = embedding
            return
        _cache[key] = embedding
        while len(_cache) > _cache_max_size:
            _cache.popitem(last=False)


def _apply_config_cache_size(config: Config) -> None:
    """Sync module cache size with config (idempotent)."""
    global _cache_max_size
    if _cache_max_size != config.embedding_cache_size:
        _cache_max_size = config.embedding_cache_size
        logger.debug("Embedding cache size set to %d", _cache_max_size)


# ---------------------------------------------------------------------------
# Synchronous encode (runs in thread via asyncio.to_thread)
# ---------------------------------------------------------------------------


def _encode_texts(texts: list[str], config: Config) -> list[list[float]]:
    """Encode a batch of texts synchronously. Called from a worker thread."""
    model = _get_model(config)
    vectors: np.ndarray = model.encode(
        texts, show_progress_bar=False, normalize_embeddings=True
    )
    return vectors.tolist()


# ---------------------------------------------------------------------------
# Public async API
# ---------------------------------------------------------------------------


async def get_embedding(text: str, config: Config) -> list[float]:
    """Get the embedding vector for a single text string.

    Returns a cached result when available; otherwise computes and caches it.
    The heavy encode() call is offloaded to a thread so the event loop stays
    responsive.
    """
    _apply_config_cache_size(config)

    key = _cache_key(text)
    cached = _cache_get(key)
    if cached is not None:
        logger.debug("Cache hit for text (len=%d)", len(text))
        return cached

    logger.debug("Cache miss, encoding text (len=%d)", len(text))
    results = await asyncio.to_thread(_encode_texts, [text], config)
    embedding = results[0]
    _cache_put(key, embedding)
    return embedding


async def get_embeddings_batch(
    texts: list[str], config: Config
) -> list[list[float]]:
    """Get embeddings for multiple texts, batching only the uncached ones.

    Checks the cache for each text first. Any misses are sent through the
    model in a single encode() call, then cached individually.
    """
    if not texts:
        return []

    _apply_config_cache_size(config)

    keys = [_cache_key(t) for t in texts]
    results: list[list[float] | None] = [None] * len(texts)
    uncached_indices: list[int] = []
    uncached_texts: list[str] = []

    for i, key in enumerate(keys):
        cached = _cache_get(key)
        if cached is not None:
            results[i] = cached
        else:
            uncached_indices.append(i)
            uncached_texts.append(texts[i])

    if uncached_texts:
        logger.debug(
            "Batch: %d cached, %d to encode",
            len(texts) - len(uncached_texts),
            len(uncached_texts),
        )
        new_embeddings = await asyncio.to_thread(
            _encode_texts, uncached_texts, config
        )
        for idx, embedding in zip(uncached_indices, new_embeddings):
            results[idx] = embedding
            _cache_put(keys[idx], embedding)

    return results  # type: ignore[return-value]


def get_model_info(config: Config) -> dict:
    """Return metadata about the current model and cache state."""
    with _cache_lock:
        cache_size = len(_cache)

    return {
        "model": config.embedding_model,
        "dimensions": config.embedding_dimensions,
        "loaded": _model is not None,
        "cache": {
            "size": cache_size,
            "max_size": _cache_max_size,
            "hits": _cache_hits,
            "misses": _cache_misses,
        },
    }
