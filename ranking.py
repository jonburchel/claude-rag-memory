"""Composite scoring and decay functions for memory ranking."""

import math
from datetime import datetime, timezone

from config import Config


def compute_recency_score(
    created_at: str,
    last_accessed: str | None = None,
) -> float:
    """Compute a recency score between 0 and 1.

    Uses exponential decay with a half-life of 30 days.
    Takes the more recent of created_at and last_accessed.

    Args:
        created_at: ISO format timestamp of memory creation.
        last_accessed: ISO format timestamp of last access, or None.

    Returns:
        Float between 0.0 and 1.0 where 1.0 is "just now".
    """
    now = datetime.now(timezone.utc)

    most_recent = datetime.fromisoformat(created_at)
    if last_accessed:
        accessed = datetime.fromisoformat(last_accessed)
        if accessed > most_recent:
            most_recent = accessed

    # Ensure timezone-aware
    if most_recent.tzinfo is None:
        most_recent = most_recent.replace(tzinfo=timezone.utc)

    days_ago = (now - most_recent).total_seconds() / 86400.0
    half_life_days = 30.0

    return math.exp(-0.693 * days_ago / half_life_days)


def compute_frequency_score(access_count: int) -> float:
    """Compute a frequency score between 0 and 1.

    Uses logarithmic scaling so early accesses matter more.

    Args:
        access_count: Number of times memory has been accessed.

    Returns:
        Float between 0.0 and 1.0.
    """
    if access_count <= 0:
        return 0.0
    # log2(access_count + 1) / log2(101) normalizes to ~1.0 at 100 accesses
    return min(1.0, math.log2(access_count + 1) / math.log2(101))


def compute_importance_score(importance: int) -> float:
    """Normalize importance (1-10) to 0.0-1.0 range.

    Args:
        importance: Integer importance value from 1 to 10.

    Returns:
        Float between 0.0 and 1.0.
    """
    return max(0.0, min(1.0, (importance - 1) / 9.0))


def compute_composite_score(
    similarity: float,
    payload: dict,
    config: Config,
) -> float:
    """Compute the final composite relevance score for a memory.

    Combines semantic similarity, recency, importance, and access frequency
    using configurable weights.

    Args:
        similarity: Cosine similarity score from Qdrant (0.0 to 1.0).
        payload: The memory's payload dict containing metadata.
        config: Server configuration with ranking weights.

    Returns:
        Composite score as a float, higher is more relevant.
    """
    recency = compute_recency_score(
        payload.get("created_at", datetime.now(timezone.utc).isoformat()),
        payload.get("last_accessed"),
    )
    importance = compute_importance_score(payload.get("importance", 5))
    frequency = compute_frequency_score(payload.get("access_count", 0))

    score = (
        similarity * config.weight_similarity
        + recency * config.weight_recency
        + importance * config.weight_importance
        + frequency * config.weight_frequency
    )

    return score
