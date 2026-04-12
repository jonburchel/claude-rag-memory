"""LanceDB storage layer for Memory MCP Server v2.

Manages two tables:
  - memories: curated, user-managed knowledge entries
  - conversations: auto-ingested Copilot CLI conversation turns
"""

import asyncio
import datetime
import json
import logging
import uuid
from typing import Optional

import lancedb
import pyarrow as pa

from config import Config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Connection singleton
# ---------------------------------------------------------------------------

_db: Optional[lancedb.DBConnection] = None


def get_db(config: Config) -> lancedb.DBConnection:
    """Get or create LanceDB connection (singleton)."""
    global _db
    if _db is None:
        path = str(config.lancedb_path)
        logger.info("Opening LanceDB at %s", path)
        _db = lancedb.connect(path)
    return _db


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------

def _memories_schema(dims: int) -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.utf8()),
        pa.field("content", pa.utf8()),
        pa.field("category", pa.utf8()),
        pa.field("importance", pa.int32()),
        pa.field("tags", pa.utf8()),
        pa.field("source", pa.utf8()),
        pa.field("pinned", pa.bool_()),
        pa.field("archived", pa.bool_()),
        pa.field("created_at", pa.utf8()),
        pa.field("last_accessed", pa.utf8()),
        pa.field("access_count", pa.int32()),
        pa.field("references", pa.utf8()),
        pa.field("vector", pa.list_(pa.float32(), dims)),
    ])


def _conversations_schema(dims: int) -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.utf8()),
        pa.field("session_id", pa.utf8()),
        pa.field("turn_index", pa.int32()),
        pa.field("role", pa.utf8()),
        pa.field("content", pa.utf8()),
        pa.field("timestamp", pa.utf8()),
        pa.field("repository", pa.utf8()),
        pa.field("branch", pa.utf8()),
        pa.field("session_summary", pa.utf8()),
        pa.field("vector", pa.list_(pa.float32(), dims)),
    ])


# ---------------------------------------------------------------------------
# Table initialization
# ---------------------------------------------------------------------------

async def ensure_tables(config: Config) -> None:
    """Ensure both tables exist with correct schema."""
    db = get_db(config)
    existing = set(await asyncio.to_thread(db.table_names))

    dims = config.embedding_dimensions

    if "memories" not in existing:
        logger.info("Creating 'memories' table")
        await asyncio.to_thread(
            db.create_table, "memories", schema=_memories_schema(dims)
        )
    else:
        logger.debug("Table 'memories' already exists")

    if "conversations" not in existing:
        logger.info("Creating 'conversations' table")
        await asyncio.to_thread(
            db.create_table, "conversations", schema=_conversations_schema(dims)
        )
    else:
        logger.debug("Table 'conversations' already exists")


def _distance_to_similarity(distance: float) -> float:
    """Convert L2 distance to 0-1 similarity score.
    
    LanceDB returns L2 (euclidean) distance where 0 = identical.
    We use 1/(1+d) which maps 0->1.0 and large distances->0.
    """
    return 1.0 / (1.0 + max(0.0, distance))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _parse_json_field(value: str) -> list:
    """Safely parse a JSON-encoded list field."""
    if not value:
        return []
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []


def _row_to_dict(row: dict) -> dict:
    """Convert a raw LanceDB row dict, parsing JSON fields."""
    out = dict(row)
    if "tags" in out:
        out["tags"] = _parse_json_field(out["tags"])
    if "references" in out:
        out["references"] = _parse_json_field(out["references"])
    # Drop the vector from returned dicts to keep payloads small
    out.pop("vector", None)
    return out


# ---------------------------------------------------------------------------
# Memory operations
# ---------------------------------------------------------------------------

async def store_memory(
    config: Config,
    content: str,
    vector: list[float],
    category: str = "general",
    importance: int = 5,
    tags: list[str] | None = None,
    source: str = "chat",
    pinned: bool = False,
    references: list[str] | None = None,
) -> str:
    """Store a new memory. Returns memory ID."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")

    memory_id = str(uuid.uuid4())
    now = _now_iso()

    record = {
        "id": memory_id,
        "content": content,
        "category": category,
        "importance": importance,
        "tags": json.dumps(tags or []),
        "source": source,
        "pinned": pinned,
        "archived": False,
        "created_at": now,
        "last_accessed": now,
        "access_count": 0,
        "references": json.dumps(references or []),
        "vector": vector,
    }

    await asyncio.to_thread(table.add, [record])
    logger.info("Stored memory %s (category=%s)", memory_id, category)
    return memory_id


async def search_memories(
    config: Config,
    query_vector: list[float],
    limit: int = 10,
    category: str | None = None,
) -> list[dict]:
    """Vector search on memories table. Returns results with similarity scores.

    Pinned memories above the pin_similarity_threshold are always included
    and merged into the results.
    """
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")

    effective_limit = min(limit, config.max_search_limit)

    # Fetch more candidates so we can filter archived and merge pinned
    fetch_limit = effective_limit * 3

    query = table.search(query_vector).limit(fetch_limit)
    if category:
        query = query.where(f"category = '{category}' AND archived = false")
    else:
        query = query.where("archived = false")

    raw = await asyncio.to_thread(query.to_list)

    # Also search for pinned memories specifically
    pinned_query = (
        table.search(query_vector)
        .limit(fetch_limit)
        .where("pinned = true AND archived = false")
    )
    pinned_raw = await asyncio.to_thread(pinned_query.to_list)

    # Build results, keyed by id to deduplicate
    seen: dict[str, dict] = {}

    for row in raw:
        row = dict(row)
        distance = row.pop("_distance", 0.0)
        similarity = _distance_to_similarity(distance)
        entry = _row_to_dict(row)
        entry["score"] = similarity
        entry["_distance"] = distance
        seen[entry["id"]] = entry

    # Merge pinned that meet threshold
    for row in pinned_raw:
        row = dict(row)
        distance = row.pop("_distance", 0.0)
        similarity = _distance_to_similarity(distance)
        if similarity >= config.pin_similarity_threshold:
            entry = _row_to_dict(row)
            entry["score"] = similarity
            entry["_distance"] = distance
            if entry["id"] not in seen:
                seen[entry["id"]] = entry

    # Sort by score descending, then trim
    results = sorted(seen.values(), key=lambda r: r["score"], reverse=True)
    return results[:effective_limit]


async def list_recent_memories(
    config: Config,
    limit: int = 20,
    category: str | None = None,
) -> list[dict]:
    """List most recent non-archived memories, sorted by created_at descending."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")

    effective_limit = min(limit, config.max_search_limit)

    where = "archived = false"
    if category:
        where += f" AND category = '{category}'"

    # LanceDB doesn't support ORDER BY natively in all backends,
    # so we fetch and sort in Python.
    raw = await asyncio.to_thread(
        lambda: table.search().where(where).limit(effective_limit * 2).to_list()
    )

    results = [_row_to_dict(dict(r)) for r in raw]
    results.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return results[:effective_limit]


async def pin_memory(config: Config, memory_id: str) -> None:
    """Set pinned=True for a memory."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")
    await asyncio.to_thread(
        table.update, where=f"id = '{memory_id}'", values={"pinned": True}
    )
    logger.info("Pinned memory %s", memory_id)


async def unpin_memory(config: Config, memory_id: str) -> None:
    """Set pinned=False for a memory."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")
    await asyncio.to_thread(
        table.update, where=f"id = '{memory_id}'", values={"pinned": False}
    )
    logger.info("Unpinned memory %s", memory_id)


async def forget_memory(config: Config, memory_id: str) -> None:
    """Hard delete a memory."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")
    await asyncio.to_thread(table.delete, f"id = '{memory_id}'")
    logger.info("Deleted memory %s", memory_id)


async def archive_memory(config: Config, memory_id: str) -> None:
    """Soft delete (set archived=True)."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")
    await asyncio.to_thread(
        table.update, where=f"id = '{memory_id}'", values={"archived": True}
    )
    logger.info("Archived memory %s", memory_id)


async def update_access(config: Config, memory_id: str) -> None:
    """Update last_accessed timestamp and increment access_count."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")

    # LanceDB update doesn't support expressions like count+1,
    # so we read-then-write the access_count.
    rows = await asyncio.to_thread(
        lambda: table.search().where(f"id = '{memory_id}'").limit(1).to_list()
    )
    if not rows:
        logger.warning("update_access: memory %s not found", memory_id)
        return

    current_count = dict(rows[0]).get("access_count", 0)
    now = _now_iso()

    await asyncio.to_thread(
        table.update,
        where=f"id = '{memory_id}'",
        values={"last_accessed": now, "access_count": current_count + 1},
    )
    logger.debug("Updated access for memory %s (count=%d)", memory_id, current_count + 1)


async def get_memory_stats(config: Config) -> dict:
    """Get aggregate stats for the memories table."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "memories")

    all_rows = await asyncio.to_thread(lambda: table.search().limit(100_000).to_list())
    rows = [dict(r) for r in all_rows]

    total = len(rows)
    by_category: dict[str, int] = {}
    by_source: dict[str, int] = {}
    pinned_count = 0
    archived_count = 0

    for r in rows:
        cat = r.get("category", "general")
        by_category[cat] = by_category.get(cat, 0) + 1

        src = r.get("source", "chat")
        by_source[src] = by_source.get(src, 0) + 1

        if r.get("pinned"):
            pinned_count += 1
        if r.get("archived"):
            archived_count += 1

    return {
        "total": total,
        "by_category": by_category,
        "by_source": by_source,
        "pinned": pinned_count,
        "archived": archived_count,
    }


# ---------------------------------------------------------------------------
# Conversation operations
# ---------------------------------------------------------------------------

async def store_conversation_turn(
    config: Config,
    session_id: str,
    turn_index: int,
    role: str,
    content: str,
    vector: list[float],
    timestamp: str,
    repository: str = "",
    branch: str = "",
    session_summary: str = "",
) -> str:
    """Store a single conversation turn. Returns turn ID."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "conversations")

    turn_id = str(uuid.uuid4())

    record = {
        "id": turn_id,
        "session_id": session_id,
        "turn_index": turn_index,
        "role": role,
        "content": content,
        "timestamp": timestamp,
        "repository": repository,
        "branch": branch,
        "session_summary": session_summary,
        "vector": vector,
    }

    await asyncio.to_thread(table.add, [record])
    logger.debug(
        "Stored conversation turn %s (session=%s, turn=%d)",
        turn_id, session_id, turn_index,
    )
    return turn_id


async def store_conversation_turns_batch(
    config: Config, turns: list[dict]
) -> int:
    """Batch store conversation turns. Returns count stored.

    Each dict must contain: session_id, turn_index, role, content, vector,
    timestamp, and optionally repository, branch, session_summary.
    """
    if not turns:
        return 0

    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "conversations")

    records = []
    for t in turns:
        records.append({
            "id": str(uuid.uuid4()),
            "session_id": t["session_id"],
            "turn_index": t["turn_index"],
            "role": t["role"],
            "content": t["content"],
            "timestamp": t["timestamp"],
            "repository": t.get("repository", ""),
            "branch": t.get("branch", ""),
            "session_summary": t.get("session_summary", ""),
            "vector": t["vector"],
        })

    await asyncio.to_thread(table.add, records)
    logger.info("Batch stored %d conversation turns", len(records))
    return len(records)


async def search_conversations(
    config: Config,
    query_vector: list[float],
    limit: int = 10,
) -> list[dict]:
    """Vector search on conversations table. Returns results with similarity scores."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "conversations")

    effective_limit = min(limit, config.max_search_limit)

    raw = await asyncio.to_thread(
        lambda: table.search(query_vector).limit(effective_limit).to_list()
    )

    results = []
    for row in raw:
        row = dict(row)
        distance = row.pop("_distance", 0.0)
        similarity = _distance_to_similarity(distance)
        row.pop("vector", None)
        row["score"] = similarity
        row["_distance"] = distance
        results.append(row)

    return results


async def get_session_turns(config: Config, session_id: str) -> list[dict]:
    """Get all turns for a specific session, ordered by turn_index."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "conversations")

    raw = await asyncio.to_thread(
        lambda: table.search()
        .where(f"session_id = '{session_id}'")
        .limit(10_000)
        .to_list()
    )

    results = []
    for row in raw:
        row = dict(row)
        row.pop("vector", None)
        results.append(row)

    results.sort(key=lambda r: r.get("turn_index", 0))
    return results


async def get_conversation_stats(config: Config) -> dict:
    """Get stats: total turns, unique sessions, date range."""
    db = get_db(config)
    table = await asyncio.to_thread(db.open_table, "conversations")

    all_rows = await asyncio.to_thread(lambda: table.search().limit(100_000).to_list())
    rows = [dict(r) for r in all_rows]

    total = len(rows)
    if total == 0:
        return {
            "total_turns": 0,
            "sessions": 0,
            "earliest": None,
            "latest": None,
        }

    sessions = {r.get("session_id") for r in rows}
    timestamps = [r.get("timestamp", "") for r in rows if r.get("timestamp")]
    timestamps.sort()

    return {
        "total_turns": total,
        "sessions": len(sessions),
        "earliest": timestamps[0] if timestamps else None,
        "latest": timestamps[-1] if timestamps else None,
    }
