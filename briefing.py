"""Session Briefing Generator for Memory MCP Server.

Pre-generates a compact context JSON file that can be served instantly
at session start, providing cross-session continuity without the latency
of embedding + vector search.

The briefing includes:
  - Recent conversation digests with session IDs for drill-down
  - Key memories (pinned + high-importance)
  - Active knowledge graph facts

No embedding or ML is required; the briefing is built from metadata
queries (SQLite + LanceDB filters) and file reads.
"""

import asyncio
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from config import Config

if TYPE_CHECKING:
    from watcher import IngestionEngine

logger = logging.getLogger(__name__)

BRIEFING_VERSION = 1


class BriefingGenerator:
    """Generates pre-baked context briefings for instant session injection."""

    def __init__(self, config: Config, engine: "IngestionEngine"):
        self.config = config
        self.engine = engine
        self._generating = False

    async def generate(self) -> dict:
        """Build and write the briefing to disk.

        Returns the briefing dict. Writes atomically (temp file + rename).
        Skips if another generation is already in progress.
        """
        if self._generating:
            logger.info("Briefing generation already in progress, skipping")
            return {}

        self._generating = True
        try:
            briefing = await self._build()
            self._write_atomic(briefing)
            BriefingGenerator.clear_stale_marker(self.config)
            logger.info(
                "Briefing generated: %d sessions, %d memories, %d facts",
                len(briefing.get("recent_sessions", [])),
                len(briefing.get("key_memories", [])),
                len(briefing.get("active_facts", [])),
            )
            return briefing
        finally:
            self._generating = False

    async def _build(self) -> dict:
        """Assemble the briefing from all sources."""
        recent_sessions = self._get_recent_sessions()
        key_memories = await self._get_key_memories()
        active_facts = self._get_active_facts()

        return {
            "version": BRIEFING_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "recent_sessions": recent_sessions,
            "key_memories": key_memories,
            "active_facts": active_facts,
        }

    def _get_recent_sessions(self) -> list[dict]:
        """Get recent session digests from session_meta table."""
        # Auto-backfill session_meta if empty but ingestion_state has data
        self.engine.backfill_session_meta()

        sessions = self.engine.get_recent_session_meta(
            days=self.config.briefing_recent_days,
            limit=self.config.briefing_max_sessions,
        )

        results = []
        for s in sessions:
            first_msg = s.get("first_user_message", "") or ""
            # Truncate to ~200 chars for the topic hint
            topic = first_msg[:200].strip()
            if len(first_msg) > 200:
                topic += "..."

            # Extract date from timestamp
            ts = s.get("first_timestamp") or s.get("last_timestamp") or ""
            date_str = ts[:10] if ts else ""

            results.append({
                "session_id": s["session_id"],
                "date": date_str,
                "topic": topic,
                "turn_count": s.get("turn_count", 0),
                "repository": s.get("repository", ""),
            })

        return results

    async def _get_key_memories(self) -> list[dict]:
        """Get pinned and high-importance memories from LanceDB."""
        from memory_store import get_db

        try:
            db = get_db(self.config)
            table = await asyncio.to_thread(db.open_table, "memories")

            # Get pinned memories
            pinned_raw = await asyncio.to_thread(
                lambda: table.search()
                .where("pinned = true AND archived = false")
                .limit(20)
                .to_list()
            )

            # Get high-importance non-pinned memories
            important_raw = await asyncio.to_thread(
                lambda: table.search()
                .where("pinned = false AND archived = false AND importance >= 8")
                .limit(15)
                .to_list()
            )

            seen_ids = set()
            results = []

            for row in list(pinned_raw) + list(important_raw):
                row = dict(row)
                mid = row.get("id", "")
                if mid in seen_ids:
                    continue
                seen_ids.add(mid)

                # Parse tags
                tags = row.get("tags", "")
                if isinstance(tags, str):
                    try:
                        tags = json.loads(tags)
                    except (json.JSONDecodeError, TypeError):
                        tags = []

                results.append({
                    "id": mid,
                    "content": row.get("content", "")[:300],
                    "category": row.get("category", ""),
                    "importance": row.get("importance", 5),
                    "tags": tags,
                    "pinned": row.get("pinned", False),
                })

            # Sort: pinned first, then by importance
            results.sort(key=lambda m: (-m.get("pinned", False), -m.get("importance", 0)))
            return results[:20]

        except Exception as exc:
            logger.error("Failed to get key memories for briefing: %s", exc)
            return []

    def _get_active_facts(self) -> list[dict]:
        """Get active KG facts."""
        try:
            from knowledge_graph import KnowledgeGraph
            kg = KnowledgeGraph(str(self.config.kg_database_path))
            facts = kg.get_all_active(limit=40)
            # Return compact format (no id, created_at, etc.)
            return [
                {
                    "subject": f["subject"],
                    "predicate": f["predicate"],
                    "object": f["object"],
                }
                for f in facts
            ]
        except Exception as exc:
            logger.error("Failed to get KG facts for briefing: %s", exc)
            return []

    def _write_atomic(self, briefing: dict) -> None:
        """Write briefing to disk atomically (temp file + rename)."""
        target = self.config.briefing_path
        target.parent.mkdir(parents=True, exist_ok=True)

        # Write to temp file in same directory, then rename
        fd, tmp_path = tempfile.mkstemp(
            dir=str(target.parent), suffix=".tmp", prefix="briefing_"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(briefing, f, indent=2, ensure_ascii=False)
            # Atomic rename (on Windows, need to remove target first)
            if target.exists():
                target.unlink()
            Path(tmp_path).rename(target)
        except Exception:
            # Clean up temp file on error
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    @staticmethod
    def get_cached(config: Config) -> dict | None:
        """Read the cached briefing if it exists and is fresh enough.

        Returns the briefing dict, or None if stale/missing.
        """
        path = config.briefing_path
        if not path.exists():
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                briefing = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read cached briefing: %s", exc)
            return None

        # Check freshness
        generated_at = briefing.get("generated_at", "")
        if not generated_at:
            return None

        try:
            gen_time = datetime.fromisoformat(generated_at)
            age_minutes = (datetime.now(timezone.utc) - gen_time).total_seconds() / 60
            if age_minutes > config.briefing_max_age_minutes:
                logger.debug(
                    "Briefing is %.1f minutes old (max %d), treating as stale",
                    age_minutes, config.briefing_max_age_minutes,
                )
                return None
        except (ValueError, TypeError):
            return None

        # Check if marked stale by a mutation
        stale_marker = config.briefing_path.with_suffix(".stale")
        if stale_marker.exists():
            logger.debug("Briefing is marked stale by mutation")
            return None

        return briefing

    @staticmethod
    def mark_stale(config: Config) -> None:
        """Mark the current briefing as stale (called after mutations)."""
        stale_marker = config.briefing_path.with_suffix(".stale")
        try:
            stale_marker.touch()
        except OSError:
            pass

    @staticmethod
    def clear_stale_marker(config: Config) -> None:
        """Remove the stale marker after regeneration."""
        stale_marker = config.briefing_path.with_suffix(".stale")
        try:
            stale_marker.unlink(missing_ok=True)
        except OSError:
            pass
