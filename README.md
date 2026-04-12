# Memory MCP Server v2

A personal memory system for Claude that stores, retrieves, and manages rich contextual memories using semantic search with local embeddings and LanceDB.

## Features

- **Zero external dependencies**: No Docker, no API keys needed
- **Local embeddings**: sentence-transformers (all-MiniLM-L6-v2), runs entirely on your machine
- **LanceDB storage**: File-based vector database, no server process required
- **Knowledge graph**: Temporal fact storage with SQLite
- **Conversation ingestion**: Auto-indexes Copilot CLI sessions for cross-tool search
- **Windows Service**: Background watcher that ingests conversations in real-time

## Quick Start

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the MCP server
python server.py
```

## Architecture

```
MCP Server (server.py)
├── memory_store.py    → LanceDB vector storage (memories + conversations)
├── embeddings.py      → Local sentence-transformers embeddings
├── ranking.py         → Composite scoring (similarity + recency + importance + frequency)
├── knowledge_graph.py → SQLite temporal fact store
└── watcher.py         → File system watcher for Copilot CLI session ingestion
```

## Configuration

All configuration is via environment variables with sensible defaults. See `config.py` for details.
