"""Memory RAG MCP Server.

A personal memory system for Claude that stores, retrieves, and manages
rich contextual memories using semantic search (RAG) with Qdrant and
OpenAI embeddings.
"""

import json
import sys
from typing import Optional

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, ConfigDict, field_validator

from config import load_config
from memory_store import (
    archive_memory,
    ensure_collection,
    find_similar_clusters,
    forget_memory,
    get_client,
    get_memory_stats,
    get_smart_context,
    list_recent_memories,
    pin_memory,
    search_memories,
    store_memory,
    unpin_memory,
)
from knowledge_graph import KnowledgeGraph

# Initialize
config = load_config()
mcp = FastMCP("memory_mcp")
kg = KnowledgeGraph(config.kg_database_path)


# ── Pydantic Input Models ──────────────────────────────────────────


class StoreMemoryInput(BaseModel):
    """Input for storing a new memory."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    content: str = Field(
        ...,
        description=(
            "The memory content to store. Should be a clear, self-contained "
            "statement (e.g., 'User works at Microsoft as a level 64 technical "
            "writer' or 'User prefers Python over JavaScript')."
        ),
        min_length=3,
        max_length=5000,
    )
    category: str = Field(
        default="general",
        description=(
            "Memory category. One of: personal, work, preference, fact, "
            "project, relationship, general."
        ),
    )
    importance: int = Field(
        default=5,
        description="Importance level from 1 (trivial) to 10 (critical).",
        ge=1,
        le=10,
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Optional tags for categorization (e.g., ['microsoft', 'career']).",
        max_length=20,
    )
    source: str = Field(
        default="chat",
        description="Source of this memory: chat, cli, or import.",
    )
    pinned: bool = Field(
        default=False,
        description="If true, this memory will always surface when remotely relevant.",
    )
    references: list[str] = Field(
        default_factory=list,
        description=(
            "Optional references to external resources (file paths, URLs, "
            "diagram locations, etc.) associated with this memory."
        ),
        max_length=10,
    )

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: str) -> str:
        valid = {
            "personal", "work", "preference", "fact",
            "project", "relationship", "general", "observation",
            "directive", "self",
        }
        if v.lower() not in valid:
            raise ValueError(
                f"Category must be one of: {', '.join(sorted(valid))}"
            )
        return v.lower()

    @field_validator("source")
    @classmethod
    def validate_source(cls, v: str) -> str:
        valid = {"chat", "cli", "import"}
        if v.lower() not in valid:
            raise ValueError(f"Source must be one of: {', '.join(sorted(valid))}")
        return v.lower()


class SearchMemoryInput(BaseModel):
    """Input for searching memories."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(
        ...,
        description=(
            "Natural language search query. Describe what you're looking for "
            "(e.g., 'user's work situation' or 'feelings about career')."
        ),
        min_length=2,
        max_length=1000,
    )
    limit: int = Field(
        default=10,
        description="Maximum number of results to return.",
        ge=1,
        le=50,
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional category filter.",
    )


class ListRecentInput(BaseModel):
    """Input for listing recent memories."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(
        default=20,
        description="Maximum number of recent memories to return.",
        ge=1,
        le=100,
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional category filter.",
    )


class MemoryIdInput(BaseModel):
    """Input for operations on a specific memory by ID."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    memory_id: str = Field(
        ...,
        description="UUID of the memory to operate on.",
        min_length=1,
    )


class ConsolidateInput(BaseModel):
    """Input for memory consolidation."""

    model_config = ConfigDict(extra="forbid")

    similarity_threshold: float = Field(
        default=0.85,
        description=(
            "Minimum similarity for memories to be considered duplicates. "
            "Higher = stricter matching (0.7 to 0.95)."
        ),
        ge=0.7,
        le=0.95,
    )
    dry_run: bool = Field(
        default=True,
        description=(
            "If true, only show what would be consolidated without making changes. "
            "Set to false to actually perform the consolidation."
        ),
    )


class SmartContextInput(BaseModel):
    """Input for smart context retrieval."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    mode: str = Field(
        default="chat",
        description=(
            "Context mode. 'coding' returns dev preferences and project context "
            "(~600 tokens). 'chat' returns broad personal context (~1200 tokens). "
            "'quick' returns minimal essential facts (~200 tokens). 'project' "
            "returns work/project focused context (~800 tokens)."
        ),
    )
    topic: str = Field(
        default="",
        description=(
            "Optional topic hint for more targeted retrieval. "
            "E.g., 'Python MCP server' or 'career frustration' or 'retirement planning'."
        ),
        max_length=500,
    )

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        valid = {"coding", "chat", "quick", "project"}
        if v.lower() not in valid:
            raise ValueError(f"Mode must be one of: {', '.join(sorted(valid))}")
        return v.lower()


# ── Tool Implementations ───────────────────────────────────────────


@mcp.tool(
    name="memory_store",
    annotations={
        "title": "Store Memory",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def tool_memory_store(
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

    Args:
        content (str): The memory text to store
        category (str): Category classification
        importance (int): 1-10 importance level
        tags (list[str]): Optional tags
        source (str): Where this memory came from
        pinned (bool): Whether to pin this memory

    Returns:
        str: JSON with the stored memory's UUID and confirmation.
    """
    params = StoreMemoryInput(
        content=content, category=category, importance=importance,
        tags=tags, source=source, pinned=pinned, references=references,
    )
    client = await get_client(config)
    await ensure_collection(client, config)

    memory_id = await store_memory(
        client=client,
        config=config,
        content=params.content,
        category=params.category,
        importance=params.importance,
        tags=params.tags,
        source=params.source,
        pinned=params.pinned,
        references=params.references,
    )

    return json.dumps({
        "status": "stored",
        "memory_id": memory_id,
        "content_preview": params.content[:100],
        "category": params.category,
        "importance": params.importance,
        "pinned": params.pinned,
    }, indent=2)


@mcp.tool(
    name="memory_search",
    annotations={
        "title": "Search Memories",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def tool_memory_search(
    query: str,
    limit: int = 10,
    category: Optional[str] = None,
) -> str:
    """Search stored memories using semantic similarity.

    Finds the most relevant memories for a given query, combining semantic
    similarity with recency, importance, and access frequency for ranking.
    Pinned memories are always included if remotely relevant.

    Args:
        query (str): Natural language search query
        limit (int): Maximum results to return
        category (str, optional): Category filter

    Returns:
        str: JSON array of matching memories with scores.
    """
    client = await get_client(config)
    await ensure_collection(client, config)

    results = await search_memories(
        client=client,
        config=config,
        query=query,
        limit=limit,
        category=category,
    )

    return json.dumps({
        "query": query,
        "result_count": len(results),
        "memories": results,
    }, indent=2)


@mcp.tool(
    name="memory_list_recent",
    annotations={
        "title": "List Recent Memories",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_memory_list_recent(
    limit: int = 20,
    category: Optional[str] = None,
) -> str:
    """List the most recently stored memories.

    Returns memories sorted by creation time (newest first). Useful for
    reviewing what has been recently stored or getting an overview.

    Args:
        limit (int): Maximum results
        category (str, optional): Category filter

    Returns:
        str: JSON array of recent memories.
    """
    client = await get_client(config)
    await ensure_collection(client, config)

    results = await list_recent_memories(
        client=client,
        config=config,
        limit=limit,
        category=category,
    )

    return json.dumps({
        "result_count": len(results),
        "memories": results,
    }, indent=2)


@mcp.tool(
    name="memory_pin",
    annotations={
        "title": "Pin Memory",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_memory_pin(memory_id: str) -> str:
    """Pin a memory so it always surfaces when remotely relevant.

    Pinned memories bypass normal ranking and appear in search results
    whenever the query has even moderate similarity.

    Args:
        memory_id (str): UUID of the memory to pin.

    Returns:
        str: Confirmation message.
    """
    client = await get_client(config)
    await pin_memory(client, config, memory_id)
    return json.dumps({
        "status": "pinned",
        "memory_id": memory_id,
    })


@mcp.tool(
    name="memory_unpin",
    annotations={
        "title": "Unpin Memory",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_memory_unpin(memory_id: str) -> str:
    """Remove pin from a memory, restoring normal ranking behavior.

    Args:
        memory_id (str): UUID of the memory to unpin.

    Returns:
        str: Confirmation message.
    """
    client = await get_client(config)
    await unpin_memory(client, config, memory_id)
    return json.dumps({
        "status": "unpinned",
        "memory_id": memory_id,
    })


@mcp.tool(
    name="memory_forget",
    annotations={
        "title": "Forget Memory",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_memory_forget(memory_id: str) -> str:
    """Permanently delete a specific memory.

    This action is irreversible. The memory and its vector will be
    removed from the database.

    Args:
        memory_id (str): UUID of the memory to delete.

    Returns:
        str: Confirmation message.
    """
    client = await get_client(config)
    await forget_memory(client, config, memory_id)
    return json.dumps({
        "status": "deleted",
        "memory_id": memory_id,
    })


@mcp.tool(
    name="memory_stats",
    annotations={
        "title": "Memory Statistics",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_memory_stats() -> str:
    """Get statistics about the memory collection.

    Shows total count, category breakdown, source breakdown,
    pinned/archived counts, and other metadata.

    Returns:
        str: JSON with memory statistics.
    """
    client = await get_client(config)
    await ensure_collection(client, config)
    stats = await get_memory_stats(client, config)
    return json.dumps(stats, indent=2)


@mcp.tool(
    name="memory_context",
    annotations={
        "title": "Smart Context Retrieval",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def tool_memory_context(
    mode: str = "chat",
    topic: str = "",
) -> str:
    """Retrieve a curated context blob optimized for the current situation.

    Intelligently selects and ranks memories based on the interaction mode.
    Use at the start of a conversation or when shifting topics to load
    relevant context without overwhelming the context window.

    Modes:
    - coding: Dev preferences, project context, tools (~600 tokens)
    - chat: Broad personal context, relationships, life (~1200 tokens)
    - quick: Just essential facts, minimal injection (~200 tokens)
    - project: Work tasks, goals, project details (~800 tokens)

    Args:
        mode (str): The context retrieval mode
        topic (str): Optional topic hint for targeting

    Returns:
        str: JSON with curated memories and token estimate.
    """
    params = SmartContextInput(mode=mode, topic=topic)
    client = await get_client(config)
    await ensure_collection(client, config)

    result = await get_smart_context(
        client=client,
        config=config,
        mode=params.mode,
        topic=params.topic,
    )

    return json.dumps(result, indent=2)


@mcp.tool(
    name="memory_consolidate",
    annotations={
        "title": "Consolidate Memories",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def tool_memory_consolidate(
    similarity_threshold: float = 0.85,
    dry_run: bool = True,
) -> str:
    """Find and optionally merge clusters of highly similar memories.

    Identifies groups of near-duplicate memories that could be consolidated
    into single, cleaner entries. Use dry_run=true first to preview.

    When dry_run=false, this will:
    1. Find clusters of similar memories
    2. Archive (soft-delete) all but the most important in each cluster
    3. Return a summary of what was consolidated

    The caller (Claude) should review clusters and create new consolidated
    memories as needed before archiving.

    Args:
        similarity_threshold (float): How similar memories must be (0.7-0.95)
        dry_run (bool): Preview only if true

    Returns:
        str: JSON with clusters found and actions taken.
    """
    client = await get_client(config)
    await ensure_collection(client, config)

    clusters = await find_similar_clusters(
        client=client,
        config=config,
        threshold=similarity_threshold,
    )

    if not clusters:
        return json.dumps({
            "status": "no_clusters_found",
            "message": "No groups of similar memories found at the current threshold.",
        })

    result = {
        "clusters_found": len(clusters),
        "clusters": [],
    }

    for i, cluster in enumerate(clusters):
        cluster_info = {
            "cluster_id": i + 1,
            "memory_count": len(cluster),
            "memories": cluster,
        }

        if not dry_run:
            sorted_by_importance = sorted(
                cluster,
                key=lambda m: (m.get("pinned", False), m.get("importance", 5)),
                reverse=True,
            )
            keeper = sorted_by_importance[0]
            archived_ids = []

            for memory in sorted_by_importance[1:]:
                await archive_memory(client, config, memory["id"])
                archived_ids.append(memory["id"])

            cluster_info["action"] = "consolidated"
            cluster_info["kept_id"] = keeper["id"]
            cluster_info["archived_ids"] = archived_ids
        else:
            cluster_info["action"] = "dry_run (no changes made)"

        result["clusters"].append(cluster_info)

    result["status"] = "consolidated" if not dry_run else "dry_run"

    return json.dumps(result, indent=2)


# ── Knowledge Graph Tools ──────────────────────────────────────────
#
# Temporal entity-relationship graph (SQLite, instant, no network cost).
# Complements vector search for structured facts and relationships.


@mcp.tool(
    name="memory_kg_add",
    annotations={
        "title": "Add Knowledge Graph Fact",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_kg_add(
    subject: str,
    predicate: str,
    object: str,
    valid_from: Optional[str] = None,
    source: str = "chat",
) -> str:
    """Add a fact or relationship to the knowledge graph.

    Stores structured entity-relationship triples with time validity.
    Idempotent: adding an identical active fact is a no-op.

    Use for facts that vector search handles poorly: names, roles,
    dates, relationships, project assignments, preferences that change.

    Args:
        subject (str): The entity (e.g., "Jon", "ProjectX", "Claude")
        predicate (str): The relationship type (e.g., "works_at", "uses", "prefers", "assigned_to")
        object (str): The target value (e.g., "Microsoft", "Python", "dark mode")
        valid_from (str): When this became true (ISO format). Defaults to now.
        source (str): Origin of the fact ("chat", "import", "inferred")

    Returns:
        str: JSON with the triple details and its ID.
    """
    result = kg.add(
        subject=subject.strip(),
        predicate=predicate.strip(),
        obj=object.strip(),
        valid_from=valid_from,
        source=source,
    )
    return json.dumps(result, indent=2)


@mcp.tool(
    name="memory_kg_query",
    annotations={
        "title": "Query Knowledge Graph",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_kg_query(
    entity: str,
    as_of: Optional[str] = None,
    include_expired: bool = False,
    predicate: Optional[str] = None,
) -> str:
    """Query all facts about an entity from the knowledge graph.

    Returns structured relationships involving this entity (as subject
    or object). Supports point-in-time queries ("what was true in January?").

    Much faster than vector search for structured lookups like:
    "Who works at X?", "What tools does Jon use?", "When did Y start?"

    Args:
        entity (str): The entity name to look up.
        as_of (str): Point-in-time query (ISO format). None = current facts only.
        include_expired (bool): If true, also return facts that are no longer valid.
        predicate (str): Optional filter to a specific relationship type.

    Returns:
        str: JSON with matching facts.
    """
    facts = kg.query(
        entity=entity.strip(),
        as_of=as_of,
        include_expired=include_expired,
        predicate=predicate,
    )
    return json.dumps({
        "entity": entity,
        "as_of": as_of or "current",
        "fact_count": len(facts),
        "facts": facts,
    }, indent=2)


@mcp.tool(
    name="memory_kg_invalidate",
    annotations={
        "title": "Invalidate Knowledge Graph Fact",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_kg_invalidate(
    subject: str,
    predicate: str,
    object: str,
    ended: Optional[str] = None,
) -> str:
    """Mark a fact as no longer valid (soft-expire).

    Does NOT delete the fact. Sets an end date so:
    - Current queries exclude it
    - Historical/timeline queries still find it
    - You preserve the full history of what changed and when

    Use when facts change: role changes, project reassignments,
    tool switches, preference updates.

    Args:
        subject (str): The entity.
        predicate (str): The relationship type.
        object (str): The old value being invalidated.
        ended (str): When it stopped being true (ISO format). Defaults to now.

    Returns:
        str: JSON with status and count of affected triples.
    """
    result = kg.invalidate(
        subject=subject.strip(),
        predicate=predicate.strip(),
        obj=object.strip(),
        ended=ended,
    )
    return json.dumps(result, indent=2)


@mcp.tool(
    name="memory_kg_timeline",
    annotations={
        "title": "Entity Timeline",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_kg_timeline(entity: str) -> str:
    """Get the chronological story of an entity.

    Returns ALL facts (current and expired) involving this entity,
    sorted by time. Shows how things evolved: role changes, project
    history, relationship developments.

    Args:
        entity (str): The entity name.

    Returns:
        str: JSON with chronologically sorted facts.
    """
    events = kg.timeline(entity.strip())
    return json.dumps({
        "entity": entity,
        "event_count": len(events),
        "timeline": events,
    }, indent=2)


@mcp.tool(
    name="memory_kg_stats",
    annotations={
        "title": "Knowledge Graph Statistics",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def tool_kg_stats() -> str:
    """Get overview statistics of the knowledge graph.

    Shows total facts, active vs expired, unique entities, relationship
    types, and top entities by fact count.

    Returns:
        str: JSON with graph statistics.
    """
    stats = kg.stats()
    return json.dumps(stats, indent=2)


# ── Server Entry Point ─────────────────────────────────────────────


if __name__ == "__main__":
    transport = "stdio"
    if "--http" in sys.argv:
        transport = "streamable-http"

    print(f"Starting Memory MCP Server (transport={transport})...", file=sys.stderr)
    mcp.run(transport=transport)
