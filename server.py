"""Memory MCP Server v2.

A personal memory system for Claude that stores, retrieves, and manages
rich contextual memories using local semantic search (RAG) with LanceDB
and sentence-transformers embeddings. Includes a temporal knowledge graph
and conversation ingestion from Copilot CLI.

No external API keys or Docker containers required.
"""

import json
import logging
import os
import sys
from pathlib import Path

# pythonw.exe sets stdout/stderr to None, which crashes uvicorn and other
# libraries that write directly to them. Redirect to devnull early.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, field_validator

from config import load_config
from embeddings import get_embedding, get_embeddings_batch, get_model_info
from knowledge_graph import KnowledgeGraph
from memory_store import (
    archive_memory,
    ensure_tables,
    forget_memory,
    get_conversation_stats,
    get_memory_stats,
    get_session_turns,
    list_recent_memories,
    pin_memory,
    search_conversations,
    search_memories,
    store_memory,
    unpin_memory,
    update_access,
)
from ranking import rank_results

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

# pythonw.exe sets sys.stderr to None; fall back to a NullHandler in that case
if sys.stderr is not None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stderr,
    )
else:
    logging.basicConfig(level=logging.INFO, handlers=[logging.NullHandler()])
logger = logging.getLogger("memory_mcp")

# ---------------------------------------------------------------------------
# Initialize
# ---------------------------------------------------------------------------

config = load_config()
mcp = FastMCP("memory_mcp")
kg = KnowledgeGraph(str(config.kg_database_path))

# Preload the embedding model in a background thread so the MCP server can
# start accepting connections immediately.  The model is thread-safe (uses a
# lock internally), so tool calls will block briefly only if they arrive
# before the ~25s load finishes.
import threading
from embeddings import _get_model

def _preload_model():
    logger.info("Preloading embedding model (background)...")
    _get_model(config)
    logger.info("Embedding model ready")

threading.Thread(target=_preload_model, daemon=True).start()


# ---------------------------------------------------------------------------
# Pydantic Input Models
# ---------------------------------------------------------------------------


class StoreInput(BaseModel):
    content: str = Field(..., description="The memory text to store")
    category: str = Field(default="general", description="Category classification")
    importance: int = Field(default=5, ge=1, le=10, description="1-10 importance level")
    tags: list[str] = Field(default_factory=list, description="Optional tags")
    source: str = Field(default="chat", description="Where this memory came from")
    pinned: bool = Field(default=False, description="Whether to pin this memory")
    references: list[str] = Field(default_factory=list, description="Optional references")


class SearchInput(BaseModel):
    query: str = Field(..., description="Natural language search query")
    limit: int = Field(default=10, ge=1, le=50, description="Maximum results")
    category: str | None = Field(default=None, description="Category filter")


class ListRecentInput(BaseModel):
    limit: int = Field(default=20, ge=1, le=50, description="Maximum results")
    category: str | None = Field(default=None, description="Category filter")


class MemoryIdInput(BaseModel):
    memory_id: str = Field(..., description="UUID of the memory")


class ContextInput(BaseModel):
    mode: str = Field(default="chat", description="Context mode: coding, chat, quick, project")
    topic: str = Field(default="", description="Optional topic hint")


class ConsolidateInput(BaseModel):
    similarity_threshold: float = Field(default=0.85, ge=0.7, le=0.95)
    dry_run: bool = Field(default=True, description="Preview only if true")


class ConvoSearchInput(BaseModel):
    query: str = Field(..., description="Natural language search query")
    limit: int = Field(default=10, ge=1, le=50, description="Maximum results")


class SessionInput(BaseModel):
    session_id: str = Field(..., description="Session UUID to retrieve")


class KGAddInput(BaseModel):
    subject: str = Field(..., description="The entity (e.g., 'Jon', 'ProjectX')")
    predicate: str = Field(..., description="The relationship (e.g., 'works_at', 'prefers')")
    object: str = Field(..., description="The target value (e.g., 'Microsoft', 'dark mode')")
    valid_from: str | None = Field(default=None, description="When this became true (ISO format)")
    source: str = Field(default="chat", description="Origin of the fact")


class KGQueryInput(BaseModel):
    entity: str = Field(..., description="Entity name to look up")
    as_of: str | None = Field(default=None, description="Point-in-time query (ISO format)")
    include_expired: bool = Field(default=False, description="Include expired facts")
    predicate: str | None = Field(default=None, description="Filter to specific relationship")


class KGInvalidateInput(BaseModel):
    subject: str = Field(..., description="The entity")
    predicate: str = Field(..., description="The relationship type")
    object: str = Field(..., description="The old value being invalidated")
    ended: str | None = Field(default=None, description="When it stopped being true")


class KGEntityInput(BaseModel):
    entity: str = Field(..., description="Entity name")


# ---------------------------------------------------------------------------
# Memory Tools
# ---------------------------------------------------------------------------


def _mark_briefing_stale() -> None:
    """Mark the briefing as stale after a mutation."""
    try:
        from briefing import BriefingGenerator
        BriefingGenerator.mark_stale(config)
    except Exception:
        pass  # Non-critical; briefing will regenerate on next watcher cycle


@mcp.tool(
    annotations={"readOnlyHint": False, "destructiveHint": False},
)
async def memory_store(
    content: str,
    category: str = "general",
    importance: int = 5,
    tags: list[str] = [],
    source: str = "chat",
    pinned: bool = False,
    references: list[str] = [],
) -> str:
    """Store a new memory about the user for future recall.

    Use this to save important facts, preferences, context, or any information
    that should persist across conversations. Memories are embedded and stored
    in a vector database for later semantic retrieval.
    """
    inp = StoreInput(
        content=content, category=category, importance=importance,
        tags=tags, source=source, pinned=pinned, references=references,
    )
    await ensure_tables(config)
    vector = await get_embedding(inp.content, config)
    memory_id = await store_memory(
        config, inp.content, vector,
        category=inp.category, importance=inp.importance,
        tags=inp.tags, source=inp.source,
        pinned=inp.pinned, references=inp.references,
    )
    logger.info("Stored memory %s", memory_id)
    _mark_briefing_stale()
    return json.dumps({"memory_id": memory_id, "status": "stored"})


@mcp.tool(annotations={"readOnlyHint": True})
async def memory_search(
    query: str,
    limit: int = 10,
    category: str | None = None,
) -> str:
    """Search stored memories using semantic similarity.

    Finds the most relevant memories for a given query, combining semantic
    similarity with recency, importance, and access frequency for ranking.
    Pinned memories are always included if remotely relevant.
    """
    inp = SearchInput(query=query, limit=limit, category=category)
    await ensure_tables(config)
    vector = await get_embedding(inp.query, config)
    results = await search_memories(config, vector, limit=inp.limit, category=inp.category)

    # Re-rank using composite scoring
    results = rank_results(results, config)

    # Update access tracking for top results (non-blocking, fire-and-forget)
    for r in results[:5]:
        try:
            await update_access(config, r["id"])
        except Exception:
            pass

    return json.dumps(results)


@mcp.tool(annotations={"readOnlyHint": True})
async def memory_list_recent(
    limit: int = 20,
    category: str | None = None,
) -> str:
    """List the most recently stored memories.

    Returns memories sorted by creation time (newest first). Useful for
    reviewing what has been recently stored or getting an overview.
    """
    inp = ListRecentInput(limit=limit, category=category)
    await ensure_tables(config)
    results = await list_recent_memories(config, limit=inp.limit, category=inp.category)
    return json.dumps(results)


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
async def memory_pin(memory_id: str) -> str:
    """Pin a memory so it always surfaces when remotely relevant.

    Pinned memories bypass normal ranking and appear in search results
    whenever the query has even moderate similarity.
    """
    await ensure_tables(config)
    await pin_memory(config, memory_id)
    _mark_briefing_stale()
    return json.dumps({"status": "pinned", "memory_id": memory_id})


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
async def memory_unpin(memory_id: str) -> str:
    """Remove pin from a memory, restoring normal ranking behavior."""
    await ensure_tables(config)
    await unpin_memory(config, memory_id)
    _mark_briefing_stale()
    return json.dumps({"status": "unpinned", "memory_id": memory_id})


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": True})
async def memory_forget(memory_id: str) -> str:
    """Permanently delete a specific memory.

    This action is irreversible. The memory and its vector will be
    removed from the database.
    """
    await ensure_tables(config)
    await forget_memory(config, memory_id)
    _mark_briefing_stale()
    return json.dumps({"status": "deleted", "memory_id": memory_id})


@mcp.tool(annotations={"readOnlyHint": True})
async def memory_stats() -> str:
    """Get statistics about the memory collection.

    Shows total count, category breakdown, source breakdown,
    pinned/archived counts, and embedding model info.
    """
    await ensure_tables(config)
    stats = await get_memory_stats(config)
    stats["embedding"] = get_model_info(config)
    return json.dumps(stats)


@mcp.tool(annotations={"readOnlyHint": True})
async def memory_context(mode: str = "chat", topic: str = "") -> str:
    """Retrieve a curated context blob optimized for the current situation.

    Intelligently selects and ranks memories based on the interaction mode.
    Use at the start of a conversation or when shifting topics to load
    relevant context without overwhelming the context window.

    Modes:
    - coding: Dev preferences, project context, tools (~600 tokens)
    - chat: Broad personal context, relationships, life (~1200 tokens)
    - quick: Just essential facts, minimal injection (~200 tokens)
    - project: Work tasks, goals, project details (~800 tokens)
    """
    from briefing import BriefingGenerator

    # Fast path: if we have a fresh briefing and no specific topic,
    # return it instantly without any embedding or search.
    if not topic:
        cached = BriefingGenerator.get_cached(config)
        if cached is not None:
            return json.dumps({
                "mode": mode,
                "topic": topic,
                "source": "briefing",
                "generated_at": cached.get("generated_at", ""),
                "recent_sessions": cached.get("recent_sessions", []),
                "key_memories": cached.get("key_memories", []),
                "active_facts": cached.get("active_facts", []),
                "token_estimate": len(json.dumps(cached)) // 4,
            })

    # Dynamic path: topic-specific search (original behavior)
    mode_configs = {
        "coding": {"query": "coding preferences tools IDE language style", "limit": 8, "max_chars": 2400},
        "chat": {"query": "personal life relationships preferences interests", "limit": 15, "max_chars": 4800},
        "quick": {"query": "essential facts identity preferences", "limit": 5, "max_chars": 800},
        "project": {"query": "work projects tasks goals deadlines", "limit": 10, "max_chars": 3200},
    }

    cfg = mode_configs.get(mode, mode_configs["chat"])
    search_query = f"{cfg['query']} {topic}".strip() if topic else cfg["query"]

    await ensure_tables(config)
    vector = await get_embedding(search_query, config)
    results = await search_memories(config, vector, limit=cfg["limit"])
    results = rank_results(results, config)

    # Trim to token budget (rough: 4 chars per token)
    memories = []
    total_chars = 0
    for r in results:
        content = r.get("content", "")
        if total_chars + len(content) > cfg["max_chars"]:
            break
        memories.append(r)
        total_chars += len(content)

    return json.dumps({
        "mode": mode,
        "topic": topic,
        "source": "dynamic",
        "memories": memories,
        "token_estimate": total_chars // 4,
    })


@mcp.tool(annotations={"readOnlyHint": False})
async def memory_refresh_briefing() -> str:
    """Regenerate the session briefing immediately.

    Use when you notice the briefing is stale or after significant
    memory/KG changes that should be reflected in future session starts.
    """
    from briefing import BriefingGenerator
    from watcher import IngestionEngine

    engine = IngestionEngine(config)
    generator = BriefingGenerator(config, engine)
    briefing = await generator.generate()

    return json.dumps({
        "status": "refreshed",
        "generated_at": briefing.get("generated_at", ""),
        "sessions": len(briefing.get("recent_sessions", [])),
        "memories": len(briefing.get("key_memories", [])),
        "facts": len(briefing.get("active_facts", [])),
    })


# ---------------------------------------------------------------------------
# Conversation Search Tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations={"readOnlyHint": True})
async def conversation_search(query: str, limit: int = 10) -> str:
    """Search through ingested Copilot CLI conversations.

    Finds conversation turns that are semantically similar to the query.
    Results include the session context, speaker role, and timestamp.
    Use this to find past discussions, decisions, or work done in previous sessions.
    """
    inp = ConvoSearchInput(query=query, limit=limit)
    await ensure_tables(config)
    vector = await get_embedding(inp.query, config)
    results = await search_conversations(config, vector, limit=inp.limit)
    return json.dumps(results)


@mcp.tool(annotations={"readOnlyHint": True})
async def conversation_get_session(session_id: str) -> str:
    """Retrieve all turns from a specific Copilot CLI session.

    Returns the full conversation in chronological order. Use this after
    finding a relevant turn via conversation_search to get the full context.
    """
    await ensure_tables(config)
    turns = await get_session_turns(config, session_id)
    return json.dumps(turns)


@mcp.tool(annotations={"readOnlyHint": True})
async def conversation_stats() -> str:
    """Get statistics about ingested conversations.

    Shows total turns, unique sessions, and date range of ingested data.
    """
    await ensure_tables(config)
    stats = await get_conversation_stats(config)
    return json.dumps(stats)


# ---------------------------------------------------------------------------
# Knowledge Graph Tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
async def memory_kg_add(
    subject: str,
    predicate: str,
    object: str,
    valid_from: str | None = None,
    source: str = "chat",
) -> str:
    """Add a fact or relationship to the knowledge graph.

    Stores structured entity-relationship triples with time validity.
    Idempotent: adding an identical active fact is a no-op.

    Use for facts that vector search handles poorly: names, roles,
    dates, relationships, project assignments, preferences that change.
    """
    inp = KGAddInput(subject=subject, predicate=predicate, object=object,
                     valid_from=valid_from, source=source)
    result = kg.add(inp.subject, inp.predicate, inp.object,
                    valid_from=inp.valid_from, source=inp.source)
    _mark_briefing_stale()
    return json.dumps(result)


@mcp.tool(annotations={"readOnlyHint": True})
async def memory_kg_query(
    entity: str,
    as_of: str | None = None,
    include_expired: bool = False,
    predicate: str | None = None,
) -> str:
    """Query all facts about an entity from the knowledge graph.

    Returns structured relationships involving this entity (as subject
    or object). Supports point-in-time queries ("what was true in January?").

    Much faster than vector search for structured lookups like:
    "Who works at X?", "What tools does Jon use?", "When did Y start?"
    """
    inp = KGQueryInput(entity=entity, as_of=as_of, include_expired=include_expired,
                       predicate=predicate)
    result = kg.query(inp.entity, as_of=inp.as_of,
                      include_expired=inp.include_expired, predicate=inp.predicate)
    return json.dumps(result)


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
async def memory_kg_invalidate(
    subject: str,
    predicate: str,
    object: str,
    ended: str | None = None,
) -> str:
    """Mark a fact as no longer valid (soft-expire).

    Does NOT delete the fact. Sets an end date so:
    - Current queries exclude it
    - Historical/timeline queries still find it
    - You preserve the full history of what changed and when

    Use when facts change: role changes, project reassignments,
    tool switches, preference updates.
    """
    inp = KGInvalidateInput(subject=subject, predicate=predicate,
                            object=object, ended=ended)
    result = kg.invalidate(inp.subject, inp.predicate, inp.object, ended=inp.ended)
    _mark_briefing_stale()
    return json.dumps(result)


@mcp.tool(annotations={"readOnlyHint": True})
async def memory_kg_timeline(entity: str) -> str:
    """Get the chronological story of an entity.

    Returns ALL facts (current and expired) involving this entity,
    sorted by time. Shows how things evolved: role changes, project
    history, relationship developments.
    """
    result = kg.timeline(entity)
    return json.dumps(result)


@mcp.tool(annotations={"readOnlyHint": True})
async def memory_kg_stats() -> str:
    """Get overview statistics of the knowledge graph.

    Shows total facts, active vs expired, unique entities, relationship
    types, and top entities by fact count.
    """
    result = kg.stats()
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Consolidation Tool
# ---------------------------------------------------------------------------


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
async def memory_consolidate(
    similarity_threshold: float = 0.85,
    dry_run: bool = True,
) -> str:
    """Find and optionally merge clusters of highly similar memories.

    Identifies groups of near-duplicate memories that could be consolidated
    into single, cleaner entries. Use dry_run=true first to preview.

    When dry_run=false, this will archive all but the most important
    memory in each cluster. Review clusters first before archiving.
    """
    await ensure_tables(config)

    # Get all non-archived memories
    all_memories = await list_recent_memories(config, limit=10000)

    if len(all_memories) < 2:
        return json.dumps({"clusters": [], "message": "Not enough memories to consolidate"})

    # Embed all content for comparison
    contents = [m["content"] for m in all_memories]
    vectors = await get_embeddings_batch(contents, config)

    # Greedy clustering
    clusters: list[list[dict]] = []
    used = set()

    for i, mem_i in enumerate(all_memories):
        if i in used:
            continue
        cluster = [mem_i]
        for j, mem_j in enumerate(all_memories):
            if j <= i or j in used:
                continue
            # Cosine similarity via dot product (vectors are normalized)
            sim = sum(a * b for a, b in zip(vectors[i], vectors[j]))
            if sim >= similarity_threshold:
                cluster.append(mem_j)
                used.add(j)
        if len(cluster) >= 2:
            used.add(i)
            clusters.append(cluster)

    if not clusters:
        return json.dumps({"clusters": [], "message": "No similar clusters found"})

    if dry_run:
        summary = []
        for cluster in clusters:
            summary.append({
                "size": len(cluster),
                "memories": [{"id": m["id"], "content": m["content"][:100]} for m in cluster],
            })
        return json.dumps({"clusters": summary, "dry_run": True})

    # Archive all but keeper (highest importance) in each cluster
    archived_count = 0
    for cluster in clusters:
        sorted_by_importance = sorted(cluster, key=lambda m: m.get("importance", 5), reverse=True)
        for mem in sorted_by_importance[1:]:
            await archive_memory(config, mem["id"])
            archived_count += 1

    return json.dumps({
        "clusters_found": len(clusters),
        "archived": archived_count,
        "dry_run": False,
    })


# ---------------------------------------------------------------------------
# Startup helpers
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent


def _cleanup_port(port: int) -> None:
    """Kill any process already bound to our port (orphan from a crashed run)."""
    import signal
    import socket
    import subprocess as _sp

    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass
    except (OSError, socket.timeout):
        return  # Port is free, nothing to do

    # Port is in use; find the PID via netstat and terminate it
    result = _sp.run(
        ["netstat", "-ano", "-p", "TCP"],
        capture_output=True, text=True,
    )
    for line in result.stdout.splitlines():
        if f":{port}" in line and "LISTENING" in line:
            parts = line.split()
            try:
                pid = int(parts[-1])
                if pid == os.getpid():
                    continue
                logger.warning("Killing orphan process %d on port %d", pid, port)
                os.kill(pid, signal.SIGTERM)
            except (ValueError, OSError) as e:
                logger.warning("Could not kill orphan: %s", e)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    transport = "stdio"
    if "--http" in sys.argv:
        transport = "streamable-http"
        port = 5123
        if "--port" in sys.argv:
            idx = sys.argv.index("--port")
            port = int(sys.argv[idx + 1])
        mcp.settings.host = "127.0.0.1"
        mcp.settings.port = port

    if "--supervised" in sys.argv and transport == "streamable-http":
        import subprocess, time
        from logging.handlers import RotatingFileHandler

        # Log supervisor events to file for post-mortem diagnostics
        log_dir = BASE_DIR / "logs"
        log_dir.mkdir(exist_ok=True)
        fh = RotatingFileHandler(
            log_dir / "supervisor.log", maxBytes=1_000_000, backupCount=3,
        )
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
        logger.addHandler(fh)

        args = [sys.executable, __file__, "--http", "--port", str(port)]
        cooldown = 5
        max_cooldown = 60

        logger.info("Supervisor: starting (PID %d)", os.getpid())

        while True:
            _cleanup_port(port)
            logger.info("Supervisor: launching server on port %s", port)
            start = time.time()
            try:
                proc = subprocess.run(args)
                returncode = proc.returncode
            except KeyboardInterrupt:
                # CTRL+C from sleep/wake or session teardown; survive and restart
                logger.warning("Supervisor: caught KeyboardInterrupt, will restart")
                returncode = -1

            elapsed = time.time() - start
            logger.warning(
                "Supervisor: server exited (code %s) after %.0fs",
                returncode, elapsed,
            )

            if elapsed > 120:
                cooldown = 5  # was stable, reset backoff

            time.sleep(cooldown)
            cooldown = min(cooldown * 2, max_cooldown)
    else:
        # When running under pythonw.exe (no console), add a file handler
        # so the child server's logs aren't lost
        if sys.stderr is None and transport == "streamable-http":
            from logging.handlers import RotatingFileHandler

            log_dir = BASE_DIR / "logs"
            log_dir.mkdir(exist_ok=True)
            fh = RotatingFileHandler(
                log_dir / "server.log", maxBytes=1_000_000, backupCount=3,
            )
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
            logging.getLogger().addHandler(fh)

        if transport == "streamable-http":
            _cleanup_port(port)
        logger.info("Starting Memory MCP Server v2 (transport=%s)", transport)
        mcp.run(transport=transport)
