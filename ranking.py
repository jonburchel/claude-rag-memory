"""Scoring and ranking module for Memory MCP Server v2.

Pure functions for computing composite relevance scores from four signals:
similarity, recency, importance, and access frequency. All functions are
side-effect-free and perform no I/O.
"""

import math
from datetime import datetime, timezone

from config import Config


def _parse_timestamp(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp string to a timezone-aware datetime.

    Handles both 'Z' suffix and '+00:00' offset formats. Naive timestamps
    are assumed UTC.
    """
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _age_in_days(timestamp: str) -> float:
    """Return the age of a timestamp in fractional days."""
    dt = _parse_timestamp(timestamp)
    delta = datetime.now(timezone.utc) - dt
    return max(delta.total_seconds() / 86400.0, 0.0)


def compute_recency_score(created_at: str, half_life_days: float = 30.0) -> float:
    """Score from 0 to 1 based on age using exponential decay.

    Returns 1.0 for a just-created memory and 0.5 when the memory is
    exactly ``half_life_days`` old. The decay constant is derived from
    the half-life so the curve is intuitive to configure.

    Args:
        created_at: ISO-8601 timestamp of when the memory was created.
        half_life_days: Number of days until the score decays to 0.5.

    Returns:
        A float in (0, 1].
    """
    if half_life_days <= 0:
        return 1.0
    age = _age_in_days(created_at)
    decay_constant = math.log(2) / half_life_days
    return math.exp(-decay_constant * age)


def compute_importance_score(importance: int) -> float:
    """Normalize importance (1-10) to the 0-1 range with linear scaling.

    Values outside [1, 10] are clamped.

    Args:
        importance: Integer importance level, ideally 1 through 10.

    Returns:
        A float in [0, 1].
    """
    clamped = max(1, min(10, importance))
    return (clamped - 1) / 9.0


def compute_frequency_score(
    access_count: int, last_accessed: str | None = None
) -> float:
    """Log-scaled frequency score with optional recency decay.

    Uses ``log2(1 + access_count)`` for diminishing returns on repeated
    access, normalized to a 0-1 range (capped at 20 accesses for the
    normalization ceiling).

    When ``last_accessed`` is provided, the raw frequency score is
    multiplied by a recency factor so that memories accessed recently
    score higher than those accessed long ago with the same count. This
    is the v2 improvement over v1's flat frequency scoring.

    Args:
        access_count: Number of times the memory has been accessed.
        last_accessed: Optional ISO-8601 timestamp of the most recent access.

    Returns:
        A float in [0, 1].
    """
    count = max(0, access_count)
    # log2(1 + count) with a normalization cap at 20 accesses
    max_log = math.log2(1 + 20)
    raw = min(math.log2(1 + count), max_log) / max_log

    if last_accessed is None:
        return raw

    # Decay factor: half-life of 14 days for access recency
    access_age = _age_in_days(last_accessed)
    access_decay = math.exp(-math.log(2) / 14.0 * access_age)
    return raw * access_decay


def compute_source_boost(source: str, config: Config) -> float:
    """Return a multiplier based on memory source.

    First-hand observations (source='chat') get a boost, bulk imports get
    a penalty.  This prevents large imported datasets from drowning out
    more recent, directly observed information.
    """
    source_lower = (source or "").lower()
    if source_lower == "chat":
        return config.source_boost_chat
    if source_lower == "import":
        return config.source_boost_import
    return config.source_boost_default


def compute_composite_score(
    similarity: float,
    created_at: str,
    importance: int,
    access_count: int,
    config: Config,
    last_accessed: str | None = None,
    source: str = "chat",
) -> float:
    """Weighted combination of all four ranking signals, with source boost.

    Args:
        similarity: Cosine similarity from vector search (0 to 1).
        created_at: ISO-8601 creation timestamp.
        importance: Importance level (1-10).
        access_count: Total access count.
        config: Config object providing weights and half-life.
        last_accessed: Optional ISO-8601 timestamp of last access.
        source: Memory source ('chat', 'import', etc.).

    Returns:
        A composite score in [0, 1].
    """
    sim = max(0.0, min(1.0, similarity))
    rec = compute_recency_score(created_at, config.recency_half_life_days)
    imp = compute_importance_score(importance)
    freq = compute_frequency_score(access_count, last_accessed)

    raw_score = (
        config.weight_similarity * sim
        + config.weight_recency * rec
        + config.weight_importance * imp
        + config.weight_frequency * freq
    )

    boosted = raw_score * compute_source_boost(source, config)
    return max(0.0, min(1.0, boosted))


def _distance_to_similarity(distance: float) -> float:
    """Convert a L2/cosine distance to a 0-1 similarity score.

    LanceDB returns ``_distance`` where 0 = identical. We convert using
    ``1 / (1 + distance)`` which maps 0 -> 1.0 and large distances -> 0.
    """
    return 1.0 / (1.0 + max(0.0, distance))


def rank_results(results: list[dict], config: Config) -> list[dict]:
    """Re-rank search results using composite scoring.

    Each result dict is expected to contain:
        - ``_distance``: raw distance from vector search
        - ``created_at``: ISO-8601 creation timestamp
        - ``importance``: integer 1-10
        - ``access_count``: integer >= 0
        - ``last_accessed``: optional ISO-8601 timestamp

    A ``score`` key is added to each result. The list is returned sorted
    by score descending (best match first). Results missing required
    fields are assigned a score of 0 and sorted to the end.

    Args:
        results: List of result dicts from vector search.
        config: Config object providing ranking weights.

    Returns:
        The same list, mutated with ``score`` keys and sorted descending.
    """
    for r in results:
        try:
            similarity = _distance_to_similarity(r.get("_distance", 1.0))
            r["score"] = compute_composite_score(
                similarity=similarity,
                created_at=r["created_at"],
                importance=r.get("importance", 5),
                access_count=r.get("access_count", 0),
                config=config,
                last_accessed=r.get("last_accessed"),
                source=r.get("source", "chat"),
            )
        except (KeyError, TypeError, ValueError):
            r["score"] = 0.0

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
