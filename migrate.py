"""One-time migration: Qdrant (old) -> LanceDB (new).

Exports all memories from the old Qdrant instance (localhost:6333),
re-embeds them with the new local embedding engine, and imports them
into the new LanceDB store. Also copies the knowledge graph database.

Usage:
    cd F:\\home\\claude-rag-memory
    python migrate.py

Prerequisites:
    - Old Qdrant instance running at localhost:6333 (docker)
    - New venv activated (has httpx, lancedb, sentence-transformers)
"""

import asyncio
import json
import logging
import shutil
import sys
import time
import uuid
from pathlib import Path

import httpx
import lancedb

# Add project root to path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from embeddings import get_embeddings_batch
from memory_store import get_db, ensure_tables, _memories_schema

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("migrate")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

QDRANT_URL = "http://localhost:6333"
COLLECTION = "claude_memories"
SCROLL_BATCH = 100  # points per Qdrant scroll request
EMBED_BATCH = 64    # texts per sentence-transformers encode call

OLD_PROJECT = Path(r"F:\home\claude-rag-memory-old")
NEW_PROJECT = Path(r"F:\home\claude-rag-memory")

PAYLOAD_FIELDS = [
    "content", "category", "importance", "tags", "source",
    "pinned", "archived", "created_at", "last_accessed",
    "access_count", "references", "conversation_id",
]


# ---------------------------------------------------------------------------
# Qdrant REST helpers
# ---------------------------------------------------------------------------

def qdrant_health(client: httpx.Client) -> bool:
    """Check if Qdrant is reachable."""
    try:
        r = client.get(f"{QDRANT_URL}/collections/{COLLECTION}")
        r.raise_for_status()
        return True
    except Exception as e:
        log.error("Cannot reach Qdrant: %s", e)
        return False


def qdrant_collection_count(client: httpx.Client) -> int:
    """Return the point count for the collection."""
    r = client.get(f"{QDRANT_URL}/collections/{COLLECTION}")
    r.raise_for_status()
    return r.json()["result"]["points_count"]


def qdrant_scroll_all(client: httpx.Client) -> list[dict]:
    """Scroll through ALL points in the collection, returning payloads."""
    points: list[dict] = []
    offset = None  # first request: no offset
    page = 0

    while True:
        body: dict = {
            "limit": SCROLL_BATCH,
            "with_payload": True,
            "with_vector": False,
        }
        if offset is not None:
            body["offset"] = offset

        r = client.post(
            f"{QDRANT_URL}/collections/{COLLECTION}/points/scroll",
            json=body,
            timeout=30.0,
        )
        r.raise_for_status()
        data = r.json()["result"]

        batch = data.get("points", [])
        points.extend(batch)
        page += 1
        log.info("  Qdrant scroll page %d: got %d points (total so far: %d)",
                 page, len(batch), len(points))

        next_offset = data.get("next_page_offset")
        if next_offset is None or len(batch) == 0:
            break
        offset = next_offset

    return points


# ---------------------------------------------------------------------------
# Payload normalization
# ---------------------------------------------------------------------------

def normalize_payload(payload: dict) -> dict:
    """Extract and normalize payload fields from a Qdrant point."""
    content = payload.get("content", "")
    category = payload.get("category", "general")
    importance = int(payload.get("importance", 5))
    source = payload.get("source", "chat")
    pinned = bool(payload.get("pinned", False))
    archived = bool(payload.get("archived", False))
    created_at = payload.get("created_at", "")
    last_accessed = payload.get("last_accessed", "")
    access_count = int(payload.get("access_count", 0))

    # tags and references may be lists or JSON strings
    tags = payload.get("tags", [])
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except (json.JSONDecodeError, TypeError):
            tags = []
    if not isinstance(tags, list):
        tags = []

    references = payload.get("references", [])
    if isinstance(references, str):
        try:
            references = json.loads(references)
        except (json.JSONDecodeError, TypeError):
            references = []
    if not isinstance(references, list):
        references = []

    return {
        "content": content,
        "category": category,
        "importance": importance,
        "tags": json.dumps(tags),
        "source": source,
        "pinned": pinned,
        "archived": archived,
        "created_at": created_at,
        "last_accessed": last_accessed,
        "access_count": access_count,
        "references": json.dumps(references),
    }


# ---------------------------------------------------------------------------
# Main migration
# ---------------------------------------------------------------------------

async def migrate_memories() -> tuple[int, int]:
    """Export from Qdrant, re-embed, import into LanceDB.

    Returns (old_count, new_count).
    """
    config = Config()

    # --- 1. Connect to Qdrant and export ---
    log.info("=" * 60)
    log.info("STEP 1: Export memories from Qdrant")
    log.info("=" * 60)

    client = httpx.Client()
    if not qdrant_health(client):
        log.error("Qdrant is not reachable at %s. Is the Docker container running?", QDRANT_URL)
        log.error("Try:  docker start <container_name>  or check docker-compose in the old project.")
        sys.exit(1)

    old_count = qdrant_collection_count(client)
    log.info("Collection '%s' has %d points", COLLECTION, old_count)

    raw_points = qdrant_scroll_all(client)
    client.close()

    log.info("Exported %d points from Qdrant", len(raw_points))

    if len(raw_points) == 0:
        log.warning("No points found. Nothing to migrate.")
        return (0, 0)

    # --- 2. Normalize payloads ---
    log.info("")
    log.info("=" * 60)
    log.info("STEP 2: Normalize payloads")
    log.info("=" * 60)

    memories = []
    skipped = 0
    for pt in raw_points:
        payload = pt.get("payload", {})
        content = payload.get("content", "")
        if not content or not content.strip():
            skipped += 1
            continue
        memories.append(normalize_payload(payload))

    log.info("Normalized %d memories (%d skipped due to empty content)", len(memories), skipped)

    # --- 3. Re-embed with local engine ---
    log.info("")
    log.info("=" * 60)
    log.info("STEP 3: Re-embed with local sentence-transformers")
    log.info("=" * 60)

    texts = [m["content"] for m in memories]
    all_vectors: list[list[float]] = []

    for batch_start in range(0, len(texts), EMBED_BATCH):
        batch_end = min(batch_start + EMBED_BATCH, len(texts))
        batch_texts = texts[batch_start:batch_end]
        log.info("  Embedding batch %d-%d of %d ...",
                 batch_start + 1, batch_end, len(texts))
        vectors = await get_embeddings_batch(batch_texts, config)
        all_vectors.extend(vectors)

    log.info("Embedded %d memories (dimension=%d)", len(all_vectors), len(all_vectors[0]))

    # --- 4. Import into LanceDB ---
    log.info("")
    log.info("=" * 60)
    log.info("STEP 4: Import into LanceDB")
    log.info("=" * 60)

    await ensure_tables(config)
    db = get_db(config)
    table = db.open_table("memories")

    # Build records with new UUIDs but preserved metadata
    records = []
    for mem, vec in zip(memories, all_vectors):
        records.append({
            "id": str(uuid.uuid4()),
            "content": mem["content"],
            "category": mem["category"],
            "importance": mem["importance"],
            "tags": mem["tags"],
            "source": mem["source"],
            "pinned": mem["pinned"],
            "archived": mem["archived"],
            "created_at": mem["created_at"],
            "last_accessed": mem["last_accessed"],
            "access_count": mem["access_count"],
            "references": mem["references"],
            "vector": vec,
        })

    # Insert in batches to avoid memory issues
    INSERT_BATCH = 200
    inserted = 0
    for i in range(0, len(records), INSERT_BATCH):
        batch = records[i:i + INSERT_BATCH]
        table.add(batch)
        inserted += len(batch)
        log.info("  Inserted %d / %d records", inserted, len(records))

    # Verify count
    new_count = table.count_rows()
    log.info("LanceDB 'memories' table now has %d rows", new_count)

    return (old_count, new_count)


def copy_knowledge_graph():
    """Copy knowledge_graph.db from old project to new."""
    log.info("")
    log.info("=" * 60)
    log.info("STEP 5: Copy knowledge graph database")
    log.info("=" * 60)

    src = OLD_PROJECT / "knowledge_graph.db"
    dst = NEW_PROJECT / "knowledge_graph.db"

    if not src.exists():
        log.warning("Source knowledge_graph.db not found at %s, skipping.", src)
        return

    if dst.exists():
        backup = dst.with_suffix(".db.bak")
        log.info("Backing up existing %s -> %s", dst.name, backup.name)
        shutil.copy2(dst, backup)

    shutil.copy2(src, dst)
    size_kb = src.stat().st_size / 1024
    log.info("Copied knowledge_graph.db (%.1f KB)", size_kb)


async def main():
    log.info("Memory Migration: Qdrant -> LanceDB")
    log.info("Old project: %s", OLD_PROJECT)
    log.info("New project: %s", NEW_PROJECT)
    log.info("")

    t0 = time.time()

    old_count, new_count = await migrate_memories()
    copy_knowledge_graph()

    elapsed = time.time() - t0

    # --- Final verification ---
    log.info("")
    log.info("=" * 60)
    log.info("VERIFICATION")
    log.info("=" * 60)
    log.info("  Qdrant (old) point count:    %d", old_count)
    log.info("  LanceDB (new) row count:     %d", new_count)

    if new_count >= old_count:
        log.info("  Status: OK (all memories migrated)")
    elif new_count > 0:
        log.warning("  Status: PARTIAL (%d memories not migrated, likely empty content)",
                    old_count - new_count)
    else:
        log.error("  Status: FAILED (no memories migrated)")

    kg_dst = NEW_PROJECT / "knowledge_graph.db"
    log.info("  Knowledge graph:             %s",
             "COPIED" if kg_dst.exists() else "MISSING")
    log.info("")
    log.info("Migration completed in %.1f seconds", elapsed)


if __name__ == "__main__":
    asyncio.run(main())
