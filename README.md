# Memory RAG MCP Server

A personal long-term memory system for Claude, powered by semantic search (RAG) with Qdrant and OpenAI embeddings.

## What It Does

Gives Claude a rich, persistent memory that works across conversations and interfaces (chat UI, CLI). Memories are stored as semantic vectors and retrieved using a composite scoring algorithm that combines:

- **Semantic similarity** (cosine distance via Qdrant)
- **Recency decay** (exponential, 30-day half-life)
- **Importance weighting** (user-defined, 1-10)
- **Access frequency** (logarithmic scaling)
- **Pin override** (pinned memories always surface if remotely relevant)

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
