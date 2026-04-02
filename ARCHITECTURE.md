# Memory RAG MCP Server — Architecture

## Overview

A personal memory system for Claude that stores, retrieves, and manages rich contextual memories from conversations. Uses semantic search (RAG) to surface the most relevant memories based on the current conversation context.

## Components

### 1. MCP Server (Python / FastMCP)
- Exposes tools that Claude can call to store and retrieve memories
- Runs via stdio transport (for local CLI use) or streamable HTTP (for remote/Azure)
- Tools:
  - `memory_store` — Store a new memory with metadata
  - `memory_search` — Semantic search for relevant memories
  - `memory_list_recent` — List most recent memories
  - `memory_pin` — Pin a memory as permanently important
  - `memory_forget` — Delete a specific memory
  - `memory_consolidate` — Merge/summarize related memories to reduce bloat
  - `memory_stats` — Show collection stats (count, categories, etc.)

### 2. Vector Database (Qdrant)
- Runs as a Docker container (local dev) or Azure Container Instance (production)
- Stores embeddings + rich payload metadata per memory
- Collection: `claude_memories`
- Vector size: 1536 (OpenAI text-embedding-3-small)
- Distance metric: Cosine

### 3. Embedding Model (OpenAI text-embedding-3-small)
- Cheap ($0.02/1M tokens), high quality for retrieval
- 1536 dimensions
- Called via OpenAI API at store time and search time

### 4. Memory Schema (per point in Qdrant)

```json
{
  "id": "uuid",
  "vector": [1536 floats],
  "payload": {
    "content": "The actual memory text",
    "category": "personal | work | preference | fact | project | relationship",
    "source": "chat | cli | import",
    "importance": 1-10,
    "pinned": false,
    "created_at": "ISO timestamp",
    "last_accessed": "ISO timestamp",
    "access_count": 0,
    "tags": ["microsoft", "career", "frustration"],
    "conversation_id": "optional ref to originating conversation"
  }
}
```

### 5. Ranking / Decay

When searching, results are ranked by a composite score:
- **Semantic similarity** (from Qdrant, cosine distance) — primary signal
- **Recency boost** — memories accessed/created recently get a bump
- **Importance weight** — higher importance memories rank higher
- **Access frequency** — frequently accessed memories get a small boost  
- **Pinned override** — pinned memories always appear if remotely relevant

Formula:
```
final_score = similarity * 0.6 + recency_score * 0.15 + importance_norm * 0.15 + frequency_score * 0.1
```
Pinned memories with similarity > 0.3 are always included.

### 6. Consolidation

Over time, memories accumulate. The consolidation tool:
- Finds clusters of semantically similar memories (similarity > 0.85)
- Merges them into a single summary memory
- Preserves the highest importance and pinned status
- Archives (soft-deletes) the originals

## Deployment Options

### Local Development
```
Docker: Qdrant on localhost:6333
MCP Server: stdio transport, launched by Claude CLI
```

### Azure Production
```
Azure Container Instance: Qdrant with persistent volume
Azure Container App or VM: MCP server with streamable HTTP
OpenAI API: embedding calls
```

## File Structure
```
memory-mcp-server/
├── ARCHITECTURE.md
├── README.md
├── requirements.txt
├── docker-compose.yml          # Qdrant + optional server
├── server.py                   # Main MCP server
├── memory_store.py             # Qdrant interaction layer
├── embeddings.py               # OpenAI embedding calls
├── ranking.py                  # Composite scoring / decay
├── config.py                   # Configuration management
└── import_chatgpt.py           # ChatGPT export parser
```
