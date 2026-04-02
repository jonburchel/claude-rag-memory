# Semantic Memory for Copilot CLI — Complete Implementation Guide

This document describes a complete personal semantic memory system for GitHub Copilot CLI (or any MCP-compatible AI assistant). It gives the assistant persistent, searchable memory across all conversations using vector similarity search (RAG) backed by Qdrant and OpenAI embeddings.

The system is implemented as an MCP (Model Context Protocol) server in Python. Once connected, the assistant can store, search, rank, pin, consolidate, and delete memories autonomously.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [What You Need](#what-you-need)
3. [Step 1: Start Qdrant via Docker](#step-1-start-qdrant-via-docker)
4. [Step 2: Create the Python Project](#step-2-create-the-python-project)
5. [Step 3: Source Files](#step-3-source-files)
6. [Step 4: Install Dependencies and Create a Virtual Environment](#step-4-install-dependencies-and-create-a-virtual-environment)
7. [Step 5: Register the MCP Server with Copilot CLI](#step-5-register-the-mcp-server-with-copilot-cli)
8. [Step 6: Configure Assistant Behavior via Custom Instructions](#step-6-configure-assistant-behavior-via-custom-instructions)
9. [Optional: Import Existing Conversations](#optional-import-existing-conversations)
10. [How It Works in Practice](#how-it-works-in-practice)
11. [Tuning and Customization](#tuning-and-customization)

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                     Copilot CLI / AI Assistant                │
│                                                              │
│  Calls MCP tools:                                            │
│    memory_store, memory_search, memory_context,              │
│    memory_pin, memory_forget, memory_consolidate, etc.       │
└──────────────────┬───────────────────────────────────────────┘
                   │ stdio (MCP protocol)
                   ▼
┌──────────────────────────────────────────────────────────────┐
│               MCP Server  (Python / FastMCP)                 │
│                                                              │
│  server.py  — Tool definitions and Pydantic input validation │
│  memory_store.py — Qdrant CRUD, search, smart context        │
│  embeddings.py — OpenAI API calls for vector generation      │
│  ranking.py — Composite scoring (similarity + recency +      │
│               importance + frequency)                        │
│  config.py — Environment-driven configuration                │
└──────────────────┬──────────────────┬────────────────────────┘
                   │                  │
                   ▼                  ▼
        ┌──────────────────┐  ┌────────────────┐
        │  Qdrant (Docker)  │  │  OpenAI API    │
        │  localhost:6333   │  │  Embeddings    │
        │                   │  │  text-embedding │
        │  Collection:      │  │  -3-small      │
        │  claude_memories  │  │  1536 dims     │
        └──────────────────┘  └────────────────┘
```

**Key design decisions:**

- **Qdrant** as the vector DB because it's lightweight, runs in a single Docker container, stores data on disk, and has excellent Python async support.
- **OpenAI text-embedding-3-small** for embeddings: cheap ($0.02/1M tokens), 1536 dimensions, high quality for retrieval tasks.
- **Composite ranking** rather than pure similarity — memories are scored using a weighted combination of semantic similarity (60%), recency decay (15%), importance (15%), and access frequency (10%).
- **Pinned memories** bypass normal ranking and always surface when even moderately relevant (similarity > 0.3).
- **Smart context modes** let the assistant request a curated, token-budgeted blob of memories appropriate for the current situation (coding, chat, quick, project).

---

## What You Need

- **Python 3.10+** (3.11 or 3.12 recommended)
- **Docker** (for running Qdrant)
- **An OpenAI API key** (for embedding generation)
- **GitHub Copilot CLI** (or any MCP-compatible client)

---

## Step 1: Start Qdrant via Docker

Create a project directory (e.g., `claude-rag-memory`) and add this `docker-compose.yml`:

```yaml
services:
  qdrant:
    image: qdrant/qdrant:latest
    container_name: memory-qdrant
    restart: unless-stopped
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - ./qdrant_data:/qdrant/storage
    environment:
      - QDRANT__SERVICE__GRPC_PORT=6334
```

Start it:

```bash
cd claude-rag-memory
docker compose up -d
```

Verify it's running by visiting http://localhost:6333/dashboard in a browser.

The `qdrant_data/` directory will persist your vector database on disk. Back this up if your memories are important to you.

---

## Step 2: Create the Python Project

Your project structure will be:

```
claude-rag-memory/
├── docker-compose.yml          # Qdrant container
├── requirements.txt            # Python dependencies
├── config.py                   # Environment-driven configuration
├── embeddings.py               # OpenAI embedding API calls
├── ranking.py                  # Composite scoring / decay functions
├── memory_store.py             # Qdrant interaction layer (all CRUD + search)
├── server.py                   # MCP server entry point (tool definitions)
├── import_chatgpt.py           # (Optional) ChatGPT conversation importer
├── store_memories.py           # (Optional) Bulk memory import utility
└── qdrant_data/                # Persistent storage (created by Docker)
```

---

## Step 3: Source Files

Create each of the following files. They are presented in dependency order (bottom-up).

### 3.1 `requirements.txt`

```
# Memory RAG MCP Server dependencies
mcp>=1.0.0,<2.0.0
qdrant-client>=1.16.0
httpx>=0.27.0
pydantic>=2.0.0
```

### 3.2 `config.py` — Configuration

All settings are driven by environment variables with sensible defaults.

```python
"""Configuration management for Memory MCP Server."""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    """Server configuration with sensible defaults, overridable via env vars."""

    # Qdrant
    qdrant_host: str = field(
        default_factory=lambda: os.getenv("QDRANT_HOST", "localhost")
    )
    qdrant_port: int = field(
        default_factory=lambda: int(os.getenv("QDRANT_PORT", "6333"))
    )
    qdrant_api_key: str | None = field(
        default_factory=lambda: os.getenv("QDRANT_API_KEY")
    )
    collection_name: str = field(
        default_factory=lambda: os.getenv("MEMORY_COLLECTION", "claude_memories")
    )

    # OpenAI Embeddings
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "text-embedding-3-small"
        )
    )
    embedding_dimensions: int = 1536

    # Ranking weights (must sum to 1.0)
    weight_similarity: float = 0.60
    weight_recency: float = 0.15
    weight_importance: float = 0.15
    weight_frequency: float = 0.10

    # Search defaults
    default_search_limit: int = 10
    max_search_limit: int = 50
    pin_similarity_threshold: float = 0.3

    # Consolidation
    consolidation_similarity_threshold: float = 0.85
    consolidation_min_cluster_size: int = 3


def load_config() -> Config:
    """Load configuration from environment variables."""
    return Config()
```

### 3.3 `embeddings.py` — OpenAI Embedding Generation

```python
"""OpenAI embedding generation."""

import httpx

from config import Config


async def get_embedding(text: str, config: Config) -> list[float]:
    """Generate an embedding vector for the given text using OpenAI API.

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

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {config.openai_api_key}",
                "Content-Type": "application/json",
            },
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
        return data["data"][0]["embedding"]


async def get_embeddings_batch(
    texts: list[str], config: Config
) -> list[list[float]]:
    """Generate embeddings for multiple texts in a single API call.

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

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {config.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "input": texts,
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
        # Sort by index to preserve order
        sorted_data = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in sorted_data]
```

### 3.4 `ranking.py` — Composite Scoring and Decay

```python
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
```

### 3.5 `memory_store.py` — Qdrant Interaction Layer

This is the largest file. It handles all CRUD operations, search with composite re-ranking, smart context retrieval, and consolidation clustering.

```python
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


async def get_client(config: Config) -> AsyncQdrantClient:
    """Create and return an async Qdrant client."""
    return AsyncQdrantClient(
        host=config.qdrant_host,
        port=config.qdrant_port,
        api_key=config.qdrant_api_key,
    )


async def ensure_collection(
    client: AsyncQdrantClient, config: Config
) -> None:
    """Ensure the memories collection exists, creating it if needed."""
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

    Generates an embedding for the content, then upserts a point into
    Qdrant with the vector and all metadata as payload.

    Returns the UUID of the stored memory.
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

    1. Embeds the query text
    2. Fetches 3x the requested limit from Qdrant (to allow re-ranking)
    3. Computes composite scores for each result
    4. Separates pinned memories (always included if similarity > threshold)
    5. Returns pinned-first, then scored results, up to the limit
    6. Updates access metadata for returned results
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
    """Update last_accessed timestamp and increment access_count."""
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
    """List the most recently created memories, sorted by creation time."""
    must_conditions = [
        FieldCondition(key="archived", match=MatchValue(value=False))
    ]
    if category:
        must_conditions.append(
            FieldCondition(key="category", match=MatchValue(value=category))
        )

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
    """Pin a memory so it always surfaces when relevant."""
    await client.set_payload(
        collection_name=config.collection_name,
        payload={"pinned": True},
        points=[memory_id],
    )
    return True


async def unpin_memory(
    client: AsyncQdrantClient, config: Config, memory_id: str
) -> bool:
    """Unpin a memory."""
    await client.set_payload(
        collection_name=config.collection_name,
        payload={"pinned": False},
        points=[memory_id],
    )
    return True


async def forget_memory(
    client: AsyncQdrantClient, config: Config, memory_id: str
) -> bool:
    """Permanently delete a memory."""
    await client.delete(
        collection_name=config.collection_name,
        points_selector=[memory_id],
    )
    return True


async def archive_memory(
    client: AsyncQdrantClient, config: Config, memory_id: str
) -> bool:
    """Soft-delete (archive) a memory."""
    await client.set_payload(
        collection_name=config.collection_name,
        payload={"archived": True},
        points=[memory_id],
    )
    return True


async def get_memory_stats(
    client: AsyncQdrantClient, config: Config
) -> dict:
    """Get statistics about the memory collection."""
    collection_info = await client.get_collection(config.collection_name)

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
    quick, project) and optional topic hint. Directives (category="directive")
    are always loaded outside the token budget.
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

    Uses greedy clustering: for each unvisited memory, find all similar
    memories above the threshold. If the cluster has >= min_cluster_size
    members, emit it.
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
```

### 3.6 `server.py` — MCP Server Entry Point

This is the main file that defines MCP tools using FastMCP. It includes Pydantic input models for validation.

```python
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

# Initialize
config = load_config()
mcp = FastMCP("memory_mcp")


# -- Pydantic Input Models ---------------------------------------------------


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


# -- Tool Implementations ----------------------------------------------------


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


# -- Server Entry Point ------------------------------------------------------


if __name__ == "__main__":
    transport = "stdio"
    if "--http" in sys.argv:
        transport = "streamable-http"

    print(f"Starting Memory MCP Server (transport={transport})...", file=sys.stderr)
    mcp.run(transport=transport)
```

### 3.7 `store_memories.py` — Bulk Import Utility (Optional)

A helper script for importing a JSON array of pre-extracted memories into Qdrant. Useful if you have memories extracted by another process (e.g., an AI agent analyzing conversation exports).

```python
"""Store extracted memories from sub-agent analysis into Qdrant.

Usage:
    python store_memories.py <memories_json_file>
    python store_memories.py --inline '<json_string>'

Each memory should have: content, category, importance, tags, pinned (optional)
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import load_config
from memory_store import ensure_collection, get_client, store_memory


async def store_memories_from_list(memories: list[dict]) -> dict:
    """Store a list of memory dicts into Qdrant."""
    config = load_config()
    client = await get_client(config)
    await ensure_collection(client, config)

    stored = 0
    errors = 0

    for i, mem in enumerate(memories):
        try:
            content = mem.get("content", "").strip()
            if not content or len(content) < 10:
                continue

            await store_memory(
                client=client,
                config=config,
                content=content,
                category=mem.get("category", "general"),
                importance=max(1, min(10, mem.get("importance", 5))),
                tags=mem.get("tags", []),
                source="import",
                pinned=mem.get("pinned", False),
            )
            stored += 1

            if (stored) % 10 == 0:
                print(f"  Stored {stored}...", file=sys.stderr)

        except Exception as e:
            errors += 1
            print(f"  Error storing memory {i}: {e}", file=sys.stderr)

    return {"stored": stored, "errors": errors, "total_input": len(memories)}


async def main():
    parser = argparse.ArgumentParser(description="Store extracted memories into Qdrant")
    parser.add_argument("file", nargs="?", help="Path to JSON file with memories array")
    parser.add_argument("--inline", help="Inline JSON string with memories array")
    args = parser.parse_args()

    if args.inline:
        memories = json.loads(args.inline)
    elif args.file:
        with open(args.file, encoding="utf-8-sig") as f:
            memories = json.load(f)
    else:
        # Read from stdin
        memories = json.load(sys.stdin)

    if isinstance(memories, dict) and "memories" in memories:
        memories = memories["memories"]

    result = await store_memories_from_list(memories)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
```

### 3.8 `import_chatgpt.py` — ChatGPT Conversation Importer (Optional)

Parses a ChatGPT data export (`conversations.json`) and imports user messages that appear to contain personal, memorable content. Uses heuristic filtering and auto-classification.

```python
"""Import memories from a ChatGPT data export.

Parses the conversations.json file from a ChatGPT export and extracts
key information to store as memories in the Qdrant vector database.

Usage:
    python import_chatgpt.py /path/to/conversations.json
    python import_chatgpt.py /path/to/conversations.json --dry-run
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from config import load_config
from memory_store import ensure_collection, get_client, store_memory


# Patterns that suggest personal/memorable content
PERSONAL_INDICATORS = [
    "i am", "i'm", "my name", "i work", "i live", "my job",
    "i prefer", "i like", "i love", "i hate", "i dislike",
    "my wife", "my husband", "my partner", "my kid", "my child",
    "my dog", "my cat", "my pet", "my family",
    "i studied", "i graduated", "my degree", "my major",
    "my salary", "i make", "i earn",
    "i'm from", "i grew up", "my hometown",
    "my hobby", "my hobbies", "in my free time",
    "i believe", "my opinion", "my view",
    "my goal", "my dream", "i want to",
    "i'm planning", "my plan",
]

# Categories to attempt to auto-classify
CATEGORY_KEYWORDS = {
    "work": ["work", "job", "career", "boss", "manager", "company", "office",
             "salary", "promotion", "meeting", "project", "deadline", "coworker",
             "microsoft", "team", "level", "review"],
    "personal": ["family", "wife", "husband", "kid", "child", "parent", "friend",
                 "health", "doctor", "exercise", "hobby", "vacation", "travel",
                 "home", "apartment", "house", "pet", "dog", "cat"],
    "preference": ["prefer", "like", "love", "hate", "dislike", "favorite",
                   "best", "worst", "always", "never"],
    "fact": ["born", "graduated", "studied", "degree", "live in", "from"],
    "project": ["building", "coding", "developing", "creating", "working on",
                "side project", "prototype", "repo", "github"],
}


def classify_category(text: str) -> str:
    """Attempt to auto-classify a memory into a category."""
    text_lower = text.lower()
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[category] = score

    if scores:
        return max(scores, key=scores.get)
    return "general"


def estimate_importance(text: str) -> int:
    """Estimate importance of a memory on a 1-10 scale."""
    text_lower = text.lower()

    if len(text) > 500:
        base = 6
    elif len(text) > 200:
        base = 5
    else:
        base = 4

    personal_count = sum(
        1 for indicator in PERSONAL_INDICATORS
        if indicator in text_lower
    )
    boost = min(3, personal_count)

    return min(10, base + boost)


def is_memorable(text: str) -> bool:
    """Determine if a message is worth storing as a memory."""
    if not text or len(text.strip()) < 50:
        return False

    text_lower = text.lower().strip()

    trivial_starts = [
        "thanks", "thank you", "ok", "okay", "sure", "yes", "no",
        "got it", "sounds good", "perfect", "great", "nice",
        "hello", "hi ", "hey ", "good morning", "good afternoon",
    ]
    for start in trivial_starts:
        if text_lower.startswith(start) and len(text) < 100:
            return False

    for indicator in PERSONAL_INDICATORS:
        if indicator in text_lower:
            return True

    if len(text) > 200:
        return True

    return False


def extract_user_messages(conversations: list[dict]) -> list[dict]:
    """Extract user messages from ChatGPT conversations export."""
    messages = []

    for conv in conversations:
        title = conv.get("title", "Untitled")
        mapping = conv.get("mapping", {})

        for node_id, node in mapping.items():
            message = node.get("message")
            if not message:
                continue

            if message.get("author", {}).get("role") != "user":
                continue

            content_parts = message.get("content", {}).get("parts", [])
            text_parts = [
                p for p in content_parts
                if isinstance(p, str) and p.strip()
            ]

            if not text_parts:
                continue

            full_text = "\n".join(text_parts)

            if is_memorable(full_text):
                create_time = message.get("create_time")
                messages.append({
                    "content": full_text,
                    "conversation_title": title,
                    "created_at": create_time,
                })

    return messages


async def import_memories(
    file_path: str,
    batch_size: int = 10,
    dry_run: bool = False,
) -> dict:
    """Import memories from a ChatGPT export file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    print(f"Loading {file_path}...", file=sys.stderr)
    with open(path) as f:
        conversations = json.load(f)

    print(
        f"Found {len(conversations)} conversations. Extracting messages...",
        file=sys.stderr,
    )
    messages = extract_user_messages(conversations)
    print(f"Found {len(messages)} memorable messages.", file=sys.stderr)

    if dry_run:
        for i, msg in enumerate(messages[:20]):
            cat = classify_category(msg["content"])
            imp = estimate_importance(msg["content"])
            preview = msg["content"][:100].replace("\n", " ")
            print(f"  [{cat}] (imp={imp}) {preview}...", file=sys.stderr)

        return {
            "status": "dry_run",
            "total_conversations": len(conversations),
            "memorable_messages": len(messages),
            "preview_shown": min(20, len(messages)),
        }

    # Actually import
    config = load_config()
    client = await get_client(config)
    await ensure_collection(client, config)

    imported = 0
    errors = 0

    for i, msg in enumerate(messages):
        try:
            category = classify_category(msg["content"])
            importance = estimate_importance(msg["content"])

            content = msg["content"][:3000]

            if msg["conversation_title"]:
                content = (
                    f"[From conversation: {msg['conversation_title']}] "
                    f"{content}"
                )

            await store_memory(
                client=client,
                config=config,
                content=content,
                category=category,
                importance=importance,
                tags=["chatgpt-import"],
                source="import",
            )
            imported += 1

            if (i + 1) % 10 == 0:
                print(
                    f"  Imported {imported}/{len(messages)}...",
                    file=sys.stderr,
                )

        except Exception as e:
            errors += 1
            print(f"  Error importing message {i}: {e}", file=sys.stderr)

    return {
        "status": "completed",
        "total_conversations": len(conversations),
        "memorable_messages": len(messages),
        "imported": imported,
        "errors": errors,
    }


async def main():
    parser = argparse.ArgumentParser(
        description="Import ChatGPT conversations as memories"
    )
    parser.add_argument(
        "file",
        help="Path to conversations.json from ChatGPT export",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be imported without storing",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Batch size for imports (default: 10)",
    )

    args = parser.parse_args()

    result = await import_memories(
        file_path=args.file,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
```

---

## Step 4: Install Dependencies and Create a Virtual Environment

```bash
cd claude-rag-memory

# Create a virtual environment
python -m venv .venv

# Activate it
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**Important:** Note the full path to the Python executable inside the venv. You will need it for the MCP configuration. For example:
- Windows: `C:\path\to\claude-rag-memory\.venv\Scripts\python.exe`
- macOS/Linux: `/path/to/claude-rag-memory/.venv/bin/python`

---

## Step 5: Register the MCP Server with Copilot CLI

Edit your Copilot CLI MCP configuration file. The location depends on your platform:

- **Copilot CLI:** `~/.copilot/mcp-config.json`

Add the memory server entry:

```json
{
  "mcpServers": {
    "memory": {
      "tools": ["*"],
      "command": "/full/path/to/claude-rag-memory/.venv/bin/python",
      "args": [
        "/full/path/to/claude-rag-memory/server.py"
      ],
      "env": {
        "OPENAI_API_KEY": "sk-proj-YOUR-KEY-HERE"
      }
    }
  }
}
```

On Windows, use backslashes and `.exe`:

```json
{
  "mcpServers": {
    "memory": {
      "tools": ["*"],
      "command": "C:\\path\\to\\claude-rag-memory\\.venv\\Scripts\\python.exe",
      "args": [
        "C:\\path\\to\\claude-rag-memory\\server.py"
      ],
      "env": {
        "OPENAI_API_KEY": "sk-proj-YOUR-KEY-HERE"
      }
    }
  }
}
```

After saving, restart Copilot CLI. The memory tools should appear in your tool list.

---

## Step 6: Configure Assistant Behavior via Custom Instructions

The MCP server gives the assistant the *ability* to store and recall memories. Custom instructions tell it *when and how* to use that ability. Without good instructions, the assistant might store too aggressively, recall too eagerly, or not use the system at all.

Create or edit `~/.copilot/copilot-instructions.md` and add a section like this (customize to your preferences):

```markdown
## Memory System

You have access to a persistent memory MCP server. Use it thoughtfully:

### At Session Start
- Do NOT call `memory_context` automatically at session start. Skip the upfront recall.
- Instead, only use `memory_search` when you genuinely need historical context
  that isn't available from the current conversation or instruction files.

### Proactive Observations
Store memories when you genuinely notice something worth preserving:
- A pattern in how the user works or thinks
- A preference the user demonstrates but doesn't explicitly state
- Project context that future sessions would benefit from

Use category="observation" and tag with "agent-noted" so the user can distinguish
your observations from their explicit memories.

### When NOT to Store
- Don't store during active coding flow. Wait for natural pauses.
- Don't store trivial or transient things (typos, minor errors, temporary frustrations).
- Don't store more than 2-3 observations per session. Quality over quantity.
- Don't store anything the user explicitly asks you not to remember.
```

> **Note:** These instructions are just a starting point. Tune them based on how you
> want the assistant to behave. Some people prefer eager recall at session start;
> others prefer on-demand only. Some want the assistant to store proactively;
> others want explicit control. The memory system supports all styles.

---

## Optional: Import Existing Conversations

### From ChatGPT

If you have a ChatGPT data export (Settings > Data controls > Export data), you can import personal content from your conversation history:

```bash
# Make sure the venv is active and OPENAI_API_KEY is set
export OPENAI_API_KEY="sk-proj-YOUR-KEY-HERE"

# Preview what would be imported
python import_chatgpt.py /path/to/conversations.json --dry-run

# Actually import
python import_chatgpt.py /path/to/conversations.json
```

### From a JSON Array

If you have memories extracted by another process (e.g., an AI agent analyzing your data), format them as a JSON array:

```json
[
  {
    "content": "User prefers Python over JavaScript for backend work",
    "category": "preference",
    "importance": 7,
    "tags": ["coding", "languages"],
    "pinned": false
  },
  {
    "content": "User works at Contoso as a senior engineer since 2020",
    "category": "work",
    "importance": 8,
    "tags": ["career", "contoso"],
    "pinned": true
  }
]
```

Then import:

```bash
python store_memories.py memories.json
```

---

## How It Works in Practice

Once everything is connected:

1. **The assistant stores memories during conversation** by calling `memory_store` with content, category, importance, and tags. Each memory is embedded via OpenAI and stored as a vector point in Qdrant.

2. **When the assistant needs context**, it calls `memory_search` with a natural language query. The server:
   - Embeds the query
   - Searches Qdrant for similar vectors (cosine similarity)
   - Re-ranks results using the composite score (similarity 60% + recency 15% + importance 15% + frequency 10%)
   - Surfaces pinned memories if they have even moderate relevance (similarity > 0.3)
   - Updates access counts and timestamps for retrieved memories

3. **Smart context mode** (`memory_context`) provides a curated, token-budgeted blob of memories. The `coding` mode returns dev preferences and project info (~600 tokens). The `chat` mode returns broad personal context (~1200 tokens). Directives (category="directive") are always loaded outside the token budget.

4. **Over time, memories accumulate.** The `memory_consolidate` tool finds clusters of near-duplicate memories (similarity > 0.85) and can archive all but the most important in each cluster.

5. **Pinning** is the user's way to say "this is important, always surface it." Pinned memories bypass normal ranking when they have even moderate similarity to the query.

---

## Tuning and Customization

### Ranking Weights

Adjust in `config.py`:

| Weight | Default | Effect |
|--------|---------|--------|
| `weight_similarity` | 0.60 | How much pure semantic match matters |
| `weight_recency` | 0.15 | How much recent memories are boosted |
| `weight_importance` | 0.15 | How much user-assigned importance matters |
| `weight_frequency` | 0.10 | How much frequently-accessed memories are boosted |

These must sum to 1.0.

### Recency Decay

The recency score uses exponential decay with a **30-day half-life** (hardcoded in `ranking.py`). A memory created 30 days ago gets a recency score of 0.5; 60 days ago gets 0.25. The `last_accessed` timestamp resets this clock whenever a memory is retrieved.

### Pin Threshold

`pin_similarity_threshold` (default 0.3) controls how loosely relevant a pinned memory can be and still surface. Lower values = pinned memories appear more often. Higher values = only when genuinely relevant.

### Memory Categories

The valid categories are: `personal`, `work`, `preference`, `fact`, `project`, `relationship`, `general`, `observation`, `directive`, `self`. You can modify the set in the `StoreMemoryInput` validator in `server.py`.

The special `directive` category is always loaded by `memory_context` regardless of mode or token budget. Use it for instructions that should always be present.

### Embedding Model

You can switch to a different OpenAI embedding model by setting the `EMBEDDING_MODEL` environment variable. If you change models, you'll need to re-embed all existing memories (or start a fresh collection) since vectors from different models are incompatible.

---

## Memory Schema Reference

Each memory stored in Qdrant has this structure:

```json
{
  "id": "uuid-string",
  "vector": [1536 floats],
  "payload": {
    "content": "The actual memory text",
    "category": "personal | work | preference | fact | project | relationship | general | observation | directive | self",
    "source": "chat | cli | import",
    "importance": 5,
    "pinned": false,
    "created_at": "2025-01-15T10:30:00+00:00",
    "last_accessed": "2025-01-20T14:00:00+00:00",
    "access_count": 3,
    "tags": ["career", "microsoft"],
    "references": ["/path/to/file", "https://example.com"],
    "conversation_id": "",
    "archived": false
  }
}
```

---

## MCP Tools Reference

| Tool | Purpose | Read-Only | Key Parameters |
|------|---------|-----------|---------------|
| `memory_store` | Store a new memory | No | content, category, importance, tags, pinned, references |
| `memory_search` | Semantic search with composite ranking | Yes (updates access metadata) | query, limit, category |
| `memory_context` | Smart context retrieval with mode-aware curation | Yes | mode (coding/chat/quick/project), topic |
| `memory_list_recent` | List newest memories | Yes | limit, category |
| `memory_pin` | Pin a memory for guaranteed surfacing | No | memory_id |
| `memory_unpin` | Remove pin from a memory | No | memory_id |
| `memory_forget` | Permanently delete a memory | No | memory_id |
| `memory_stats` | Collection statistics | Yes | (none) |
| `memory_consolidate` | Find/merge duplicate memories | No | similarity_threshold, dry_run |
