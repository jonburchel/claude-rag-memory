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

    # Ranking weights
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

    # Knowledge Graph (SQLite, local, no network cost)
    kg_database_path: str = field(
        default_factory=lambda: os.getenv(
            "KG_DATABASE_PATH",
            os.path.join(os.path.dirname(__file__), "knowledge_graph.db"),
        )
    )


def load_config() -> Config:
    """Load configuration from environment variables."""
    return Config()
