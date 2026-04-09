# Memory RAG MCP Server

A personal long-term memory system for Claude, powered by semantic search (RAG) with Qdrant and OpenAI embeddings, plus a temporal knowledge graph for structured facts.

## What It Does

Gives Claude a rich, persistent memory that works across conversations and interfaces (chat UI, CLI). Two complementary systems:

### Vector Memory (Qdrant)
Stores memories as semantic vectors, retrieved using a composite scoring algorithm:

- **Semantic similarity** (cosine distance via Qdrant)
- **Recency decay** (exponential, 30-day half-life)
- **Importance weighting** (user-defined, 1-10)
- **Access frequency** (logarithmic scaling)
- **Pin override** (pinned memories always surface if remotely relevant)

### Knowledge Graph (SQLite)
Stores structured entity-relationship facts with temporal validity. Instant local lookups for things vector search handles poorly: names, roles, dates, relationships, project assignments. Supports point-in-time queries ("what was true in January?") and entity timelines.

## Performance

The server uses several optimizations for fast response times:

- **Singleton Qdrant client** with connection pooling (eliminates per-call connection overhead)
- **Collection existence cache** (verified once per server lifetime, not per call)
- **Persistent HTTP client** for OpenAI embeddings (reuses TCP connections)
- **LRU embedding cache** (256 entries, ~3MB; repeated search queries hit cache instead of OpenAI API)

## Quick Start

### Prerequisites
- Python 3.10+
- Docker (for Qdrant)
- OpenAI API key

### 1. Start Qdrant

```bash
cd memory-mcp-server
docker compose up -d
```

Verify at http://localhost:6333/dashboard

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Environment Variables

```bash
export OPENAI_API_KEY="sk-..."
# Optional:
export QDRANT_HOST="localhost"
export QDRANT_PORT="6333"
export MEMORY_COLLECTION="claude_memories"
```

### 4. Connect to Claude CLI

Add to your Claude CLI MCP configuration (typically `~/.claude/claude_desktop_config.json` or similar):

```json
{
  "mcpServers": {
    "memory": {
      "command": "python",
      "args": ["/path/to/memory-mcp-server/server.py"],
      "env": {
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

### 5. (Optional) Import ChatGPT History

When your ChatGPT export arrives:

```bash
# Preview what would be imported
python import_chatgpt.py /path/to/conversations.json --dry-run

# Actually import
python import_chatgpt.py /path/to/conversations.json
```

## MCP Tools

Once connected, Claude has access to these tools:

### Vector Memory
| Tool | Description |
|------|-------------|
| `memory_store` | Store a new memory with category, importance, tags, references |
| `memory_search` | Semantic search with composite ranking |
| `memory_context` | **Smart context retrieval** with mode-aware curation (coding/chat/quick/project) |
| `memory_list_recent` | List newest memories |
| `memory_pin` | Pin a memory for guaranteed surfacing |
| `memory_unpin` | Remove pin from a memory |
| `memory_forget` | Permanently delete a memory |
| `memory_stats` | Collection statistics |
| `memory_consolidate` | Find and merge duplicate memories |

### Knowledge Graph
| Tool | Description |
|------|-------------|
| `memory_kg_add` | Add a structured fact (subject-predicate-object triple) |
| `memory_kg_query` | Query all facts about an entity, with optional time filtering |
| `memory_kg_invalidate` | Mark a fact as no longer valid (soft-expire, preserves history) |
| `memory_kg_timeline` | Get chronological story of an entity |
| `memory_kg_stats` | Graph overview: entities, predicates, top entities |

## Memory Schema

Each memory is stored with:

- **content**: The memory text
- **category**: personal, work, preference, fact, project, relationship, general
- **importance**: 1-10 scale
- **tags**: Freeform labels
- **source**: chat, cli, or import
- **pinned**: Boolean for priority surfacing
- **references**: File paths, URLs, or resource pointers associated with the memory
- **created_at / last_accessed**: Timestamps for decay scoring
- **access_count**: For frequency scoring

## Azure Deployment

For production use on Azure:

1. **Qdrant**: Deploy as Azure Container Instance with persistent volume
2. **MCP Server**: Run with `--http` flag for streamable HTTP transport
3. **Networking**: Ensure the MCP server can reach Qdrant and OpenAI API

```bash
# Run with HTTP transport for remote access
python server.py --http
```

Set `QDRANT_HOST` to your Azure container's IP/hostname.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design document.
