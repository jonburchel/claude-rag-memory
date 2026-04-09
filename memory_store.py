"""Qdrant interaction layer for memory storage and retrieval."""

import uuid
from datetime import datetime, timezone

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    UpdateStatus,
    VectorParams,
)

from config import Config
from embeddings import get_embedding, get_embeddings_batch
from ranking import compute_composite_score

# Singleton client and collection verification flag.
# Eliminates redundant connection setup and collection-exists checks
# on every MCP tool call (was 2 network round-trips per call, now 0).
_client_singleton: AsyncQdrantClient | None = None
_collection_verified: bool = False


async def get_client(config: Config) -> AsyncQdrantClient:
    """Return a cached singleton Qdrant client.

    The client is created once and reused for the lifetime of the server
    process. AsyncQdrantClient is designed for concurrent async use.

    Args:
        config: Server configuration.

    Returns:
        AsyncQdrantClient instance.
    """
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = AsyncQdrantClient(
            host=config.qdrant_host,
            port=config.qdrant_port,
            api_key=config.qdrant_api_key,
        )
    return _client_singleton


async def ensure_collection(
    client: AsyncQdrantClient, config: Config
) -> None:
    """Ensure the memories collection exists (checked once per server lifetime).

    After the first successful check, subsequent calls are no-ops.

    Args:
        client: Qdrant client.
        config: Server configuration.
    """
    global _collection_verified
    if _collection_verified:
        return

    collections = await client.get_collections()
    collection_names = [c.name for c in collections.collections]

    if config.collection_name not in collection_names:
        await client.create_collection(
            collection_name=config.collection_name,
            vectors_config=VectorParams(
                size=config.embedding_dimensions,
                distance=Distance.COSINE,
            ),
        )

    _collection_verified = True


async def store_memory(
    client: AsyncQdrantClient,
    config: Config,
    content: str,
    category: str = "general",
    importance: int = 5,
    tags: list[str] | None = None,
    source: str = "chat",
    pinned: bool = False,
    conversation_id: str | None = None,
    references: list[str] | None = None,
) -> str:
    """Store a new memory in the vector database.

    Args:
        client: Qdrant client.
        config: Server configuration.
        content: The memory text content.
        category: Memory category (personal, work, preference, etc.).
        importance: Importance level from 1-10.
        tags: Optional list of tags.
        source: Source of the memory (chat, cli, import).
        pinned: Whether this memory should be pinned.
        conversation_id: Optional conversation reference.
        references: Optional list of file paths, URLs, or resource references.

    Returns:
        The UUID of the stored memory.
    """
    vector = await get_embedding(content, config)
    memory_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    point = PointStruct(
        id=memory_id,
        vector=vector,
        payload={
            "content": content,
            "category": category,
            "importance": max(1, min(10, importance)),
            "tags": tags or [],
            "source": source,
            "pinned": pinned,
            "created_at": now,
            "last_accessed": now,
            "access_count": 0,
            "conversation_id": conversation_id or "",
            "references": references or [],
            "archived": False,
        },
    )

    result = await client.upsert(
        collection_name=config.collection_name,
        points=[point],
        wait=True,
    )

    if result.status != UpdateStatus.COMPLETED:
        raise RuntimeError(f"Failed to store memory: {result.status}")

    return memory_id


async def search_memories(
    client: AsyncQdrantClient,
    config: Config,
    query: str,
    limit: int = 10,
    category: str | None = None,
    include_archived: bool = False,
) -> list[dict]:
    """Search for relevant memories using semantic similarity + composite ranking.

    Args:
        client: Qdrant client.
        config: Server configuration.
        query: The search query text.
        limit: Maximum number of results to return.
        category: Optional category filter.
        include_archived: Whether to include archived memories.

    Returns:
        List of memory dicts sorted by composite relevance score.
    """
    query_vector = await get_embedding(query, config)
    limit = min(limit, config.max_search_limit)

    # Build filter conditions
    must_conditions = []
    if not include_archived:
        must_conditions.append(
            FieldCondition(key="archived", match=MatchValue(value=False))
        )
    if category:
        must_conditions.append(
            FieldCondition(key="category", match=MatchValue(value=category))
        )

    search_filter = Filter(must=must_conditions) if must_conditions else None

    # Fetch more than needed so we can re-rank
    fetch_limit = min(limit * 3, config.max_search_limit)

    results = await client.query_points(
        collection_name=config.collection_name,
        query=query_vector,
        query_filter=search_filter,
        limit=fetch_limit,
        with_payload=True,
        score_threshold=0.15,
    )
    results = results.points

    # Compute composite scores and re-rank
    scored_memories = []
    pinned_memories = []

    for result in results:
        payload = result.payload
        composite_score = compute_composite_score(
            similarity=result.score,
            payload=payload,
            config=config,
        )

        memory = {
            "id": result.id,
            "content": payload.get("content", ""),
            "category": payload.get("category", ""),
            "importance": payload.get("importance", 5),
            "tags": payload.get("tags", []),
            "pinned": payload.get("pinned", False),
            "created_at": payload.get("created_at", ""),
            "source": payload.get("source", ""),
            "similarity": round(result.score, 4),
            "composite_score": round(composite_score, 4),
            "access_count": payload.get("access_count", 0),
        }

        if payload.get("pinned") and result.score >= config.pin_similarity_threshold:
            pinned_memories.append(memory)
        else:
            scored_memories.append(memory)

    # Sort by composite score
    scored_memories.sort(key=lambda m: m["composite_score"], reverse=True)

    # Pinned memories always come first, then scored
    combined = pinned_memories + scored_memories

    # Update access metadata for returned results
    for memory in combined[:limit]:
        await _update_access(client, config, memory["id"])

    return combined[:limit]


async def _update_access(
    client: AsyncQdrantClient, config: Config, memory_id: str
) -> None:
    """Update last_accessed timestamp and increment access_count.

    Args:
        client: Qdrant client.
        config: Server configuration.
        memory_id: UUID of the memory to update.
    """
    try:
        points = await client.retrieve(
            collection_name=config.collection_name,
            ids=[memory_id],
            with_payload=True,
        )
        if points:
            payload = points[0].payload
            await client.set_payload(
                collection_name=config.collection_name,
                payload={
                    "last_accessed": datetime.now(timezone.utc).isoformat(),
                    "access_count": payload.get("access_count", 0) + 1,
                },
                points=[memory_id],
            )
    except Exception:
        # Non-critical: don't fail the search if access tracking fails
        pass


async def list_recent_memories(
    client: AsyncQdrantClient,
    config: Config,
    limit: int = 20,
    category: str | None = None,
) -> list[dict]:
    """List the most recently created memories.

    Args:
        client: Qdrant client.
        config: Server configuration.
        limit: Maximum number of results.
        category: Optional category filter.

    Returns:
        List of memory dicts sorted by creation time (newest first).
    """
    must_conditions = [
        FieldCondition(key="archived", match=MatchValue(value=False))
    ]
    if category:
        must_conditions.append(
            FieldCondition(key="category", match=MatchValue(value=category))
        )

    # Qdrant scroll to get all, then sort client-side
    # (For large collections, you'd want a payload index on created_at)
    result = await client.scroll(
        collection_name=config.collection_name,
        scroll_filter=Filter(must=must_conditions),
        limit=min(limit * 2, 200),
        with_payload=True,
        with_vectors=False,
    )

    points = result[0]

    memories = []
    for point in points:
        payload = point.payload
        memories.append({
            "id": point.id,
            "content": payload.get("content", ""),
            "category": payload.get("category", ""),
            "importance": payload.get("importance", 5),
            "tags": payload.get("tags", []),
            "pinned": payload.get("pinned", False),
            "created_at": payload.get("created_at", ""),
            "source": payload.get("source", ""),
            "access_count": payload.get("access_count", 0),
        })

    # Sort by created_at descending
    memories.sort(key=lambda m: m.get("created_at", ""), reverse=True)

    return memories[:limit]


async def pin_memory(
    client: AsyncQdrantClient, config: Config, memory_id: str
) -> bool:
    """Pin a memory so it always surfaces when relevant.

    Args:
        client: Qdrant client.
        config: Server configuration.
        memory_id: UUID of the memory to pin.

    Returns:
        True if successful.
    """
    await client.set_payload(
        collection_name=config.collection_name,
        payload={"pinned": True},
        points=[memory_id],
    )
    return True


async def unpin_memory(
    client: AsyncQdrantClient, config: Config, memory_id: str
) -> bool:
    """Unpin a memory.

    Args:
        client: Qdrant client.
        config: Server configuration.
        memory_id: UUID of the memory to unpin.

    Returns:
        True if successful.
    """
    await client.set_payload(
        collection_name=config.collection_name,
        payload={"pinned": False},
        points=[memory_id],
    )
    return True


async def forget_memory(
    client: AsyncQdrantClient, config: Config, memory_id: str
) -> bool:
    """Permanently delete a memory.

    Args:
        client: Qdrant client.
        config: Server configuration.
        memory_id: UUID of the memory to delete.

    Returns:
        True if successful.
    """
    await client.delete(
        collection_name=config.collection_name,
        points_selector=[memory_id],
    )
    return True


async def archive_memory(
    client: AsyncQdrantClient, config: Config, memory_id: str
) -> bool:
    """Soft-delete (archive) a memory.

    Args:
        client: Qdrant client.
        config: Server configuration.
        memory_id: UUID of the memory to archive.

    Returns:
        True if successful.
    """
    await client.set_payload(
        collection_name=config.collection_name,
        payload={"archived": True},
        points=[memory_id],
    )
    return True


async def get_memory_stats(
    client: AsyncQdrantClient, config: Config
) -> dict:
    """Get statistics about the memory collection.

    Args:
        client: Qdrant client.
        config: Server configuration.

    Returns:
        Dict with memory statistics.
    """
    collection_info = await client.get_collection(config.collection_name)

    # Count by scrolling (for small-medium collections this is fine)
    all_points, _ = await client.scroll(
        collection_name=config.collection_name,
        limit=10000,
        with_payload=True,
        with_vectors=False,
    )

    categories = {}
    pinned_count = 0
    archived_count = 0
    sources = {}

    for point in all_points:
        payload = point.payload or {}
        cat = payload.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

        src = payload.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1

        if payload.get("pinned"):
            pinned_count += 1
        if payload.get("archived"):
            archived_count += 1

    return {
        "total_memories": collection_info.points_count,
        "active_memories": collection_info.points_count - archived_count,
        "archived_memories": archived_count,
        "pinned_memories": pinned_count,
        "categories": categories,
        "sources": sources,
        "vector_dimensions": config.embedding_dimensions,
    }


async def get_smart_context(
    client: AsyncQdrantClient,
    config: Config,
    mode: str,
    topic: str = "",
) -> dict:
    """Retrieve a curated, compact context blob appropriate for the situation.

    Adjusts what memories to surface based on the mode (coding, chat,
    quick, project) and optional topic hint.

    Args:
        client: Qdrant client.
        config: Server configuration.
        mode: One of 'coding', 'chat', 'quick', 'project'.
        topic: Optional topic hint for more targeted retrieval.

    Returns:
        Dict with mode, token estimate, and curated memory list.
    """
    # Always-load directives (outside token budget, loaded every session)
    directive_filter = Filter(
        must=[
            FieldCondition(key="category", match=MatchValue(value="directive")),
            FieldCondition(key="archived", match=MatchValue(value=False)),
        ]
    )
    directive_results, _ = await client.scroll(
        collection_name=config.collection_name,
        scroll_filter=directive_filter,
        limit=50,
        with_payload=True,
        with_vectors=False,
    )

    directives = []
    directive_ids = set()
    for point in directive_results:
        directive_ids.add(point.id)
        directives.append({
            "id": point.id,
            "content": point.payload.get("content", ""),
            "category": "directive",
            "importance": point.payload.get("importance", 5),
            "tags": point.payload.get("tags", []),
            "pinned": point.payload.get("pinned", False),
            "source": "directive_always",
        })

    # Mode-specific search strategies
    mode_configs = {
        "coding": {
            "categories": ["preference", "project", "work"],
            "limit": 8,
            "max_tokens": 600,
            "base_queries": [
                "coding preferences tools IDE language style",
            ],
        },
        "chat": {
            "categories": None,  # All categories
            "limit": 12,
            "max_tokens": 1200,
            "base_queries": [
                "user personal context background",
            ],
        },
        "quick": {
            "categories": ["fact", "preference"],
            "limit": 3,
            "max_tokens": 200,
            "base_queries": [],
        },
        "project": {
            "categories": ["project", "work", "preference"],
            "limit": 10,
            "max_tokens": 800,
            "base_queries": [
                "current projects work tasks goals",
            ],
        },
    }

    mode_config = mode_configs.get(mode, mode_configs["chat"])

    # Build search queries based on mode and topic
    queries = list(mode_config["base_queries"])

    if topic:
        queries.insert(0, topic)
        if mode == "coding":
            queries.append(f"project {topic} technical details")
        elif mode == "project":
            queries.append(f"project {topic}")

    # If no queries at all, use a generic one
    if not queries:
        queries = ["user context"]

    # Collect unique memories across all queries (skip directive IDs)
    seen_ids = set(directive_ids)
    all_memories = []

    for query in queries:
        results = await search_memories(
            client=client,
            config=config,
            query=query,
            limit=mode_config["limit"],
            category=None,  # Search broadly, filter after
        )

        for mem in results:
            if mem["id"] not in seen_ids:
                seen_ids.add(mem["id"])

                # Category filtering (if specified for this mode)
                if mode_config["categories"]:
                    if mem["category"] in mode_config["categories"]:
                        all_memories.append(mem)
                    elif mem.get("pinned"):
                        # Pinned memories always pass
                        all_memories.append(mem)
                else:
                    all_memories.append(mem)

    # Also fetch any pinned memories (always relevant regardless of mode)
    pinned_filter = Filter(
        must=[
            FieldCondition(key="pinned", match=MatchValue(value=True)),
            FieldCondition(key="archived", match=MatchValue(value=False)),
        ]
    )
    pinned_results, _ = await client.scroll(
        collection_name=config.collection_name,
        scroll_filter=pinned_filter,
        limit=20,
        with_payload=True,
        with_vectors=False,
    )

    for point in pinned_results:
        if point.id not in seen_ids:
            seen_ids.add(point.id)
            all_memories.append({
                "id": point.id,
                "content": point.payload.get("content", ""),
                "category": point.payload.get("category", ""),
                "importance": point.payload.get("importance", 5),
                "tags": point.payload.get("tags", []),
                "pinned": True,
                "source": "pinned_always",
            })

    # Sort: pinned first, then by composite score, then importance
    all_memories.sort(
        key=lambda m: (
            m.get("pinned", False),
            m.get("composite_score", 0),
            m.get("importance", 5),
        ),
        reverse=True,
    )

    # Trim to token budget (rough estimate: 1 token ~= 4 chars)
    max_chars = mode_config["max_tokens"] * 4
    curated = []
    char_count = 0

    for mem in all_memories:
        content_len = len(mem["content"])
        if char_count + content_len > max_chars:
            remaining = max_chars - char_count
            if remaining > 100:
                truncated = mem.copy()
                truncated["content"] = mem["content"][:remaining] + "..."
                curated.append(truncated)
            break
        curated.append(mem)
        char_count += content_len

    # Prepend directives (always loaded, outside token budget)
    final_memories = directives + curated

    total_chars = sum(len(m["content"]) for m in final_memories)
    estimated_tokens = total_chars // 4

    return {
        "mode": mode,
        "topic": topic or "(none)",
        "directives_loaded": len(directives),
        "memories_retrieved": len(final_memories),
        "estimated_tokens": estimated_tokens,
        "memories": final_memories,
    }


async def find_similar_clusters(
    client: AsyncQdrantClient,
    config: Config,
    threshold: float = 0.85,
    min_cluster_size: int = 3,
) -> list[list[dict]]:
    """Find clusters of highly similar memories for consolidation.

    Args:
        client: Qdrant client.
        config: Server configuration.
        threshold: Minimum cosine similarity to consider memories as similar.
        min_cluster_size: Minimum memories in a cluster to be worth consolidating.

    Returns:
        List of clusters, where each cluster is a list of memory dicts.
    """
    # Get all non-archived memories with vectors
    all_points, _ = await client.scroll(
        collection_name=config.collection_name,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="archived", match=MatchValue(value=False))
            ]
        ),
        limit=10000,
        with_payload=True,
        with_vectors=True,
    )

    if len(all_points) < min_cluster_size:
        return []

    # Simple greedy clustering
    used = set()
    clusters = []

    for i, point in enumerate(all_points):
        if point.id in used:
            continue

        # Search for similar to this point
        results = await client.query_points(
            collection_name=config.collection_name,
            query=point.vector,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="archived", match=MatchValue(value=False)
                    )
                ]
            ),
            limit=20,
            score_threshold=threshold,
            with_payload=True,
        )
        results = results.points

        cluster_points = []
        for result in results:
            if result.id not in used:
                cluster_points.append({
                    "id": result.id,
                    "content": result.payload.get("content", ""),
                    "importance": result.payload.get("importance", 5),
                    "pinned": result.payload.get("pinned", False),
                    "created_at": result.payload.get("created_at", ""),
                    "similarity": round(result.score, 4),
                })

        if len(cluster_points) >= min_cluster_size:
            for cp in cluster_points:
                used.add(cp["id"])
            clusters.append(cluster_points)

    return clusters
