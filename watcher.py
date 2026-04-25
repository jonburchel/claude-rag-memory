"""Conversation ingestion and file watching service for Memory MCP Server v2.

Parses Copilot CLI events.jsonl files to extract user/assistant messages,
tracks ingestion state for incremental processing, and watches the
session-state directory for new/modified sessions.

Usage:
    python watcher.py --backfill          # Process all existing sessions
    python watcher.py --watch             # Watch for new sessions
    python watcher.py --backfill --watch  # Backfill then watch
"""

import asyncio
import json
import logging
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

from config import Config, load_config
from embeddings import get_embeddings_batch
from memory_store import ensure_tables, store_conversation_turns_batch

logger = logging.getLogger(__name__)

MAX_CONTENT_LENGTH = 5000
DEBOUNCE_SECONDS = 2.0


# ---------------------------------------------------------------------------
# ConversationParser
# ---------------------------------------------------------------------------


class ConversationParser:
    """Parses events.jsonl files into conversation turns."""

    def parse_session(self, events_path: Path) -> dict:
        """Parse a session's events.jsonl.

        Returns:
            {
                "session_id": str,
                "repository": str,
                "branch": str,
                "turns": [
                    {"turn_index": int, "role": "user"|"assistant",
                     "content": str, "timestamp": str}
                ]
            }
        """
        session_id = events_path.parent.name
        repository = ""
        branch = ""

        # Try to get repo/branch from workspace.yaml
        workspace_path = events_path.parent / "workspace.yaml"
        if workspace_path.exists():
            try:
                with open(workspace_path, "r", encoding="utf-8") as f:
                    ws = yaml.safe_load(f)
                if isinstance(ws, dict):
                    repository = ws.get("repository", "") or ""
                    branch = ws.get("branch", "") or ""
            except Exception as exc:
                logger.debug("Could not parse workspace.yaml for %s: %s", session_id, exc)

        turns = []
        turn_index = 0

        with open(events_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type", "")
                data = event.get("data", {})
                timestamp = event.get("timestamp", "")

                # Extract session metadata from session.start if available
                if event_type == "session.start":
                    if not session_id and data.get("sessionId"):
                        session_id = data["sessionId"]
                    ctx = data.get("context", {})
                    if ctx.get("cwd") and not repository:
                        repository = ctx["cwd"]
                    continue

                if event_type == "user.message":
                    content = data.get("content", "")
                    if content:
                        turns.append({
                            "turn_index": turn_index,
                            "role": "user",
                            "content": content[:MAX_CONTENT_LENGTH],
                            "timestamp": timestamp,
                        })
                        turn_index += 1

                elif event_type == "assistant.message":
                    content = data.get("content", "")
                    if content:
                        turns.append({
                            "turn_index": turn_index,
                            "role": "assistant",
                            "content": content[:MAX_CONTENT_LENGTH],
                            "timestamp": timestamp,
                        })
                        turn_index += 1

        return {
            "session_id": session_id,
            "repository": repository,
            "branch": branch,
            "turns": turns,
        }

    def parse_session_from_line(
        self, events_path: Path, start_line: int = 0
    ) -> tuple[dict, int]:
        """Parse a session starting from a specific line number.

        Returns (parsed_result, total_line_count).
        Only turns from lines >= start_line are included.
        """
        session_id = events_path.parent.name
        repository = ""
        branch = ""

        workspace_path = events_path.parent / "workspace.yaml"
        if workspace_path.exists():
            try:
                with open(workspace_path, "r", encoding="utf-8") as f:
                    ws = yaml.safe_load(f)
                if isinstance(ws, dict):
                    repository = ws.get("repository", "") or ""
                    branch = ws.get("branch", "") or ""
            except Exception:
                pass

        turns = []
        # We need to count all turns (even in skipped lines) to assign correct turn_index
        total_turn_index = 0
        total_lines = 0

        with open(events_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f):
                total_lines = line_num + 1
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type", "")
                data = event.get("data", {})
                timestamp = event.get("timestamp", "")

                if event_type == "session.start":
                    if data.get("sessionId"):
                        session_id = data["sessionId"]
                    ctx = data.get("context", {})
                    if ctx.get("cwd") and not repository:
                        repository = ctx["cwd"]
                    continue

                if event_type in ("user.message", "assistant.message"):
                    content = data.get("content", "")
                    if content:
                        role = "user" if event_type == "user.message" else "assistant"
                        if line_num >= start_line:
                            turns.append({
                                "turn_index": total_turn_index,
                                "role": role,
                                "content": content[:MAX_CONTENT_LENGTH],
                                "timestamp": timestamp,
                            })
                        total_turn_index += 1

        return (
            {
                "session_id": session_id,
                "repository": repository,
                "branch": branch,
                "turns": turns,
            },
            total_lines,
        )


# ---------------------------------------------------------------------------
# IngestionEngine
# ---------------------------------------------------------------------------


class IngestionEngine:
    """Manages incremental ingestion of conversation data."""

    def __init__(self, config: Config):
        self.config = config
        self.parser = ConversationParser()
        self._init_state_db()

    def _init_state_db(self) -> None:
        """Initialize the SQLite ingestion state database."""
        db_path = str(self.config.ingestion_state_path)
        self._state_db = sqlite3.connect(db_path, check_same_thread=False)
        self._state_db.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_state (
                session_id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                last_line_count INTEGER DEFAULT 0,
                last_modified TEXT,
                last_ingested TEXT
            )
        """)
        self._state_db.execute("""
            CREATE TABLE IF NOT EXISTS session_meta (
                session_id TEXT PRIMARY KEY,
                first_user_message TEXT,
                turn_count INTEGER DEFAULT 0,
                repository TEXT DEFAULT '',
                branch TEXT DEFAULT '',
                first_timestamp TEXT,
                last_timestamp TEXT,
                updated_at TEXT
            )
        """)
        self._state_db.commit()
        logger.info("Ingestion state DB initialized at %s", db_path)

    def get_last_line_count(self, session_id: str) -> int:
        """Get the last processed line count for a session."""
        row = self._state_db.execute(
            "SELECT last_line_count FROM ingestion_state WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return row[0] if row else 0

    def _update_state(
        self, session_id: str, file_path: str, line_count: int
    ) -> None:
        """Update ingestion state for a session."""
        now = datetime.now(timezone.utc).isoformat()
        self._state_db.execute(
            """
            INSERT INTO ingestion_state (session_id, file_path, last_line_count, last_modified, last_ingested)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                last_line_count = excluded.last_line_count,
                last_modified = excluded.last_modified,
                last_ingested = excluded.last_ingested
            """,
            (session_id, file_path, line_count, now, now),
        )
        self._state_db.commit()

    def _update_session_meta(self, session_id: str, parsed: dict) -> None:
        """Update session metadata for briefing generation."""
        turns = parsed.get("turns", [])
        user_turns = [t for t in turns if t.get("role") == "user"]
        first_user_msg = user_turns[0]["content"][:500] if user_turns else ""

        all_turns_full = self._get_full_turn_count(session_id)

        timestamps = [t.get("timestamp", "") for t in turns if t.get("timestamp")]
        first_ts = min(timestamps) if timestamps else ""
        last_ts = max(timestamps) if timestamps else ""

        # Merge with existing meta (incremental ingestion may not have first message)
        existing = self._state_db.execute(
            "SELECT first_user_message, first_timestamp FROM session_meta WHERE session_id = ?",
            (session_id,),
        ).fetchone()

        if existing and existing[0]:
            first_user_msg = existing[0]
        if existing and existing[1] and (not first_ts or existing[1] < first_ts):
            first_ts = existing[1]

        now = datetime.now(timezone.utc).isoformat()
        self._state_db.execute(
            """
            INSERT INTO session_meta (session_id, first_user_message, turn_count,
                                      repository, branch, first_timestamp, last_timestamp, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                first_user_message = COALESCE(NULLIF(excluded.first_user_message, ''),
                                              session_meta.first_user_message),
                turn_count = MAX(excluded.turn_count, session_meta.turn_count),
                repository = COALESCE(NULLIF(excluded.repository, ''), session_meta.repository),
                branch = COALESCE(NULLIF(excluded.branch, ''), session_meta.branch),
                first_timestamp = CASE
                    WHEN session_meta.first_timestamp IS NULL OR session_meta.first_timestamp = ''
                    THEN excluded.first_timestamp
                    WHEN excluded.first_timestamp = '' THEN session_meta.first_timestamp
                    ELSE MIN(excluded.first_timestamp, session_meta.first_timestamp)
                END,
                last_timestamp = MAX(excluded.last_timestamp, session_meta.last_timestamp),
                updated_at = excluded.updated_at
            """,
            (session_id, first_user_msg, all_turns_full,
             parsed.get("repository", ""), parsed.get("branch", ""),
             first_ts, last_ts, now),
        )
        self._state_db.commit()

    def _get_full_turn_count(self, session_id: str) -> int:
        """Get the total turn count from ingestion state file path."""
        row = self._state_db.execute(
            "SELECT file_path FROM ingestion_state WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return 0
        try:
            events_path = Path(row[0])
            if not events_path.exists():
                return 0
            count = 0
            with open(events_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                        if event.get("type") in ("user.message", "assistant.message"):
                            count += 1
                    except json.JSONDecodeError:
                        continue
            return count
        except Exception:
            return 0

    def get_recent_session_meta(self, days: int = 7, limit: int = 20) -> list[dict]:
        """Get metadata for recent sessions, for briefing generation."""
        cutoff = datetime.now(timezone.utc)
        cutoff_str = (cutoff - __import__("datetime").timedelta(days=days)).isoformat()

        rows = self._state_db.execute(
            """SELECT session_id, first_user_message, turn_count,
                      repository, branch, first_timestamp, last_timestamp
               FROM session_meta
               WHERE last_timestamp > ? OR updated_at > ?
               ORDER BY COALESCE(last_timestamp, updated_at) DESC
               LIMIT ?""",
            (cutoff_str, cutoff_str, limit),
        ).fetchall()

        return [
            {
                "session_id": row[0],
                "first_user_message": row[1],
                "turn_count": row[2],
                "repository": row[3],
                "branch": row[4],
                "first_timestamp": row[5],
                "last_timestamp": row[6],
            }
            for row in rows
        ]

    async def ingest_session(self, session_dir: Path) -> int:
        """Ingest new turns from a single session. Returns count of new turns ingested."""
        events_path = session_dir / "events.jsonl"
        if not events_path.exists():
            return 0

        session_id = session_dir.name
        last_line = self.get_last_line_count(session_id)

        parsed, total_lines = self.parser.parse_session_from_line(
            events_path, start_line=last_line
        )

        if total_lines <= last_line:
            return 0

        new_turns = parsed["turns"]
        if not new_turns:
            # File grew but no new user/assistant messages; update state anyway
            self._update_state(session_id, str(events_path), total_lines)
            return 0

        # Batch embed all new turn contents
        contents = [t["content"] for t in new_turns]
        try:
            vectors = await get_embeddings_batch(contents, self.config)
        except Exception as exc:
            logger.error("Embedding failed for session %s: %s", session_id, exc)
            return 0

        # Build records for storage
        records = []
        for turn, vector in zip(new_turns, vectors):
            records.append({
                "session_id": session_id,
                "turn_index": turn["turn_index"],
                "role": turn["role"],
                "content": turn["content"],
                "timestamp": turn["timestamp"],
                "repository": parsed["repository"],
                "branch": parsed["branch"],
                "vector": vector,
            })

        try:
            stored = await store_conversation_turns_batch(self.config, records)
        except Exception as exc:
            logger.error("Storage failed for session %s: %s", session_id, exc)
            return 0

        self._update_state(session_id, str(events_path), total_lines)
        self._update_session_meta(session_id, parsed)
        logger.info(
            "Ingested %d new turns from session %s", stored, session_id
        )
        return stored

    async def backfill_all(self, session_base_dir: Optional[Path] = None) -> dict:
        """Process all existing sessions. Returns stats dict."""
        base = session_base_dir or self.config.copilot_session_dir

        if not base.exists():
            logger.warning("Session directory does not exist: %s", base)
            return {"sessions_found": 0, "sessions_processed": 0, "turns_ingested": 0, "errors": 0}

        await ensure_tables(self.config)

        session_dirs = sorted(
            [d for d in base.iterdir() if d.is_dir() and (d / "events.jsonl").exists()]
        )

        total = len(session_dirs)
        processed = 0
        turns_ingested = 0
        errors = 0

        logger.info("Backfill: found %d sessions to process", total)

        for i, session_dir in enumerate(session_dirs, 1):
            logger.info("Processing session %d of %d: %s", i, total, session_dir.name)
            try:
                count = await self.ingest_session(session_dir)
                turns_ingested += count
                processed += 1
            except Exception as exc:
                logger.error(
                    "Error processing session %s: %s", session_dir.name, exc
                )
                errors += 1

        stats = {
            "sessions_found": total,
            "sessions_processed": processed,
            "turns_ingested": turns_ingested,
            "errors": errors,
        }
        logger.info("Backfill complete: %s", stats)
        return stats

    def backfill_session_meta(self) -> int:
        """Populate session_meta for all sessions in ingestion_state that
        don't already have metadata. Returns count of sessions updated."""
        rows = self._state_db.execute(
            """SELECT i.session_id, i.file_path
               FROM ingestion_state i
               LEFT JOIN session_meta m ON i.session_id = m.session_id
               WHERE m.session_id IS NULL"""
        ).fetchall()

        if not rows:
            logger.info("Session meta is up to date, nothing to backfill")
            return 0

        logger.info("Backfilling session_meta for %d sessions", len(rows))
        count = 0
        for session_id, file_path in rows:
            try:
                events_path = Path(file_path)
                if not events_path.exists():
                    continue
                parsed = self.parser.parse_session(events_path)
                self._update_session_meta(session_id, parsed)
                count += 1
            except Exception as exc:
                logger.debug("Meta backfill failed for %s: %s", session_id, exc)

        logger.info("Backfilled session_meta for %d sessions", count)
        return count


# ---------------------------------------------------------------------------
# SessionWatcher
# ---------------------------------------------------------------------------


class SessionWatcher:
    """Watches for new/modified session files using watchdog."""

    def __init__(self, config: Config, engine: IngestionEngine):
        self.config = config
        self.engine = engine
        self._observer = None
        self._debounce_timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def start(self) -> None:
        """Start watching in background thread."""
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler
        except ImportError:
            logger.error("watchdog package not installed. Run: pip install watchdog")
            return

        watch_dir = self.config.copilot_session_dir
        if not watch_dir.exists():
            logger.warning("Watch directory does not exist, creating: %s", watch_dir)
            watch_dir.mkdir(parents=True, exist_ok=True)

        self._loop = asyncio.get_event_loop()

        watcher_self = self

        class _Handler(FileSystemEventHandler):
            def on_modified(self, event):
                if event.is_directory:
                    return
                if event.src_path.endswith("events.jsonl"):
                    watcher_self._debounced_ingest(Path(event.src_path))

            def on_created(self, event):
                if event.is_directory:
                    return
                if event.src_path.endswith("events.jsonl"):
                    watcher_self._debounced_ingest(Path(event.src_path))

        self._observer = Observer()
        self._observer.schedule(_Handler(), str(watch_dir), recursive=True)
        self._observer.daemon = True
        self._observer.start()
        logger.info("Watching for session changes in %s", watch_dir)

    def _debounced_ingest(self, events_path: Path) -> None:
        """Schedule ingestion with debounce to avoid processing partial writes."""
        session_dir = events_path.parent
        key = str(session_dir)

        with self._lock:
            if key in self._debounce_timers:
                self._debounce_timers[key].cancel()

            timer = threading.Timer(
                DEBOUNCE_SECONDS,
                self._trigger_ingest,
                args=(session_dir,),
            )
            timer.daemon = True
            self._debounce_timers[key] = timer
            timer.start()

    def _trigger_ingest(self, session_dir: Path) -> None:
        """Fire the actual ingestion (called after debounce settles)."""
        key = str(session_dir)
        with self._lock:
            self._debounce_timers.pop(key, None)

        logger.debug("Change detected, ingesting %s", session_dir.name)

        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._safe_ingest(session_dir), self._loop
            )
        else:
            # Fallback: create a new event loop for this thread
            asyncio.run(self._safe_ingest(session_dir))

    async def _safe_ingest(self, session_dir: Path) -> None:
        """Ingest with error handling so the watcher keeps running."""
        try:
            await ensure_tables(self.config)
            count = await self.engine.ingest_session(session_dir)
            if count > 0:
                logger.info(
                    "Watcher ingested %d turns from %s", count, session_dir.name
                )
                self._schedule_briefing_refresh()
        except Exception as exc:
            logger.error(
                "Watcher ingestion error for %s: %s", session_dir.name, exc
            )

    def _schedule_briefing_refresh(self) -> None:
        """Schedule a coalesced briefing refresh (debounced to prevent stampede)."""
        with self._lock:
            if hasattr(self, "_briefing_timer") and self._briefing_timer is not None:
                self._briefing_timer.cancel()

            self._briefing_timer = threading.Timer(
                5.0,  # 5 second debounce after last ingestion
                self._trigger_briefing_refresh,
            )
            self._briefing_timer.daemon = True
            self._briefing_timer.start()

    def _trigger_briefing_refresh(self) -> None:
        """Fire the briefing regeneration."""
        with self._lock:
            self._briefing_timer = None

        logger.info("Regenerating session briefing...")

        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._safe_briefing_refresh(), self._loop
            )
        else:
            asyncio.run(self._safe_briefing_refresh())

    async def _safe_briefing_refresh(self) -> None:
        """Generate briefing with error handling."""
        try:
            from briefing import BriefingGenerator
            generator = BriefingGenerator(self.config, self.engine)
            await generator.generate()
            logger.info("Session briefing regenerated successfully")
        except Exception as exc:
            logger.error("Briefing generation failed: %s", exc)

    def stop(self) -> None:
        """Stop watching."""
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5)
            logger.info("Watcher stopped")

        with self._lock:
            for timer in self._debounce_timers.values():
                timer.cancel()
            self._debounce_timers.clear()
            if hasattr(self, "_briefing_timer") and self._briefing_timer is not None:
                self._briefing_timer.cancel()
                self._briefing_timer = None
            if hasattr(self, "_periodic_timer") and self._periodic_timer is not None:
                self._periodic_timer.cancel()
                self._periodic_timer = None

    def start_periodic_briefing(self) -> None:
        """Start periodic briefing regeneration on a timer."""
        interval = self.config.briefing_regen_interval_minutes * 60

        def _tick():
            self._trigger_briefing_refresh()
            with self._lock:
                self._periodic_timer = threading.Timer(interval, _tick)
                self._periodic_timer.daemon = True
                self._periodic_timer.start()

        with self._lock:
            self._periodic_timer = threading.Timer(interval, _tick)
            self._periodic_timer.daemon = True
            self._periodic_timer.start()

        logger.info(
            "Periodic briefing refresh every %d minutes",
            self.config.briefing_regen_interval_minutes,
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config()
    engine = IngestionEngine(config)

    if "--generate-briefing" in sys.argv:
        from briefing import BriefingGenerator
        await ensure_tables(config)
        generator = BriefingGenerator(config, engine)
        await generator.generate()
        print(f"Briefing generated at {config.briefing_path}")
        if "--backfill" not in sys.argv and "--watch" not in sys.argv:
            return

    if "--backfill" in sys.argv:
        await ensure_tables(config)
        stats = await engine.backfill_all()
        print(f"Backfill complete: {stats}")
        # Regenerate briefing after backfill
        from briefing import BriefingGenerator
        generator = BriefingGenerator(config, engine)
        await generator.generate()
        print(f"Briefing regenerated after backfill")

    if "--watch" in sys.argv:
        await ensure_tables(config)
        watcher = SessionWatcher(config, engine)
        watcher.start()
        watcher.start_periodic_briefing()
        print(f"Watching {config.copilot_session_dir} for changes... (Ctrl+C to stop)")
        try:
            while True:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping watcher...")
            watcher.stop()

    if ("--backfill" not in sys.argv and "--watch" not in sys.argv
            and "--generate-briefing" not in sys.argv):
        print("Usage: python watcher.py [--backfill] [--watch] [--generate-briefing]")
        print("  --backfill           Process all existing sessions")
        print("  --watch              Watch for new/modified sessions")
        print("  --generate-briefing  Generate session briefing (one-shot)")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
