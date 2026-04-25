"""Configuration management for Memory MCP Server v2."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Server configuration with sensible defaults, overridable via env vars."""

    # Project paths
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("MEMORY_DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
        )
    )

    # LanceDB
    lancedb_path: Path = field(default=None)

    # Embeddings (local, no API key needed)
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
        )
    )
    embedding_dimensions: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSIONS", "384"))
    )
    embedding_cache_size: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_CACHE_SIZE", "512"))
    )

    # Ranking weights
    weight_similarity: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_SIMILARITY", "0.55"))
    )
    weight_recency: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_RECENCY", "0.20"))
    )
    weight_importance: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_IMPORTANCE", "0.15"))
    )
    weight_frequency: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_FREQUENCY", "0.10"))
    )
    recency_half_life_days: float = field(
        default_factory=lambda: float(os.getenv("RECENCY_HALF_LIFE_DAYS", "30.0"))
    )

    # Source-aware scoring: boost first-hand observations, penalize bulk imports
    source_boost_chat: float = field(
        default_factory=lambda: float(os.getenv("SOURCE_BOOST_CHAT", "1.10"))
    )
    source_boost_import: float = field(
        default_factory=lambda: float(os.getenv("SOURCE_BOOST_IMPORT", "0.90"))
    )
    source_boost_default: float = field(
        default_factory=lambda: float(os.getenv("SOURCE_BOOST_DEFAULT", "1.0"))
    )

    # Search defaults
    default_search_limit: int = 10
    max_search_limit: int = 50
    pin_similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("PIN_SIMILARITY_THRESHOLD", "0.4"))
    )

    # Consolidation
    consolidation_similarity_threshold: float = 0.85
    consolidation_min_cluster_size: int = 3

    # Knowledge Graph (SQLite)
    kg_database_path: Path = field(default=None)

    # Conversation ingestion
    copilot_session_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "COPILOT_SESSION_DIR",
                os.path.expanduser("~/.copilot/session-state"),
            )
        )
    )
    ingestion_state_path: Path = field(default=None)

    # Session briefing (pre-baked context for instant startup)
    briefing_path: Path = field(default=None)
    briefing_max_age_minutes: int = field(
        default_factory=lambda: int(os.getenv("BRIEFING_MAX_AGE_MINUTES", "120"))
    )
    briefing_recent_days: int = field(
        default_factory=lambda: int(os.getenv("BRIEFING_RECENT_DAYS", "7"))
    )
    briefing_max_sessions: int = field(
        default_factory=lambda: int(os.getenv("BRIEFING_MAX_SESSIONS", "20"))
    )
    briefing_regen_interval_minutes: int = field(
        default_factory=lambda: int(os.getenv("BRIEFING_REGEN_INTERVAL", "5"))
    )

    def __post_init__(self):
        """Resolve derived paths after init."""
        if self.lancedb_path is None:
            self.lancedb_path = self.data_dir / "lancedb_data"
        if self.kg_database_path is None:
            self.kg_database_path = self.data_dir / "knowledge_graph.db"
        if self.ingestion_state_path is None:
            self.ingestion_state_path = self.data_dir / "ingestion_state.db"
        if self.briefing_path is None:
            self.briefing_path = self.data_dir / "briefing.json"


def load_config() -> Config:
    """Load configuration from environment variables."""
    return Config()
