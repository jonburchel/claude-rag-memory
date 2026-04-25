"""Temporal Knowledge Graph backed by SQLite.

Stores entity-relationship triples with time validity windows, enabling
point-in-time queries like "what was true in January?" and chronological
timelines of how facts evolved. All operations are synchronous SQLite
(instant, no network cost). The graph complements the vector store for
structured facts that vector search handles poorly.

v2: Added structured logging throughout for observability.
"""

import logging
import os
import sqlite3
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    """Temporal entity-relationship graph stored in SQLite.

    Typical usage:
        kg = KnowledgeGraph("knowledge_graph.db")
        kg.add("Jon", "works_at", "Microsoft", source="chat")
        kg.add("Jon", "role", "Technical Writer", source="chat")
        kg.query("Jon")  # -> all current facts about Jon
        kg.invalidate("Jon", "role", "Technical Writer")
        kg.add("Jon", "role", "Senior Technical Writer", source="chat")
        kg.timeline("Jon")  # -> chronological story
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._init_db()
        logger.info("KnowledgeGraph initialized at %s", db_path)

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS triples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL COLLATE NOCASE,
                    predicate TEXT NOT NULL COLLATE NOCASE,
                    object TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_until TEXT,
                    source TEXT DEFAULT 'chat',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_triples_subject
                    ON triples(subject);
                CREATE INDEX IF NOT EXISTS idx_triples_object
                    ON triples(object);
                CREATE INDEX IF NOT EXISTS idx_triples_predicate
                    ON triples(predicate);
                CREATE INDEX IF NOT EXISTS idx_triples_valid
                    ON triples(valid_from, valid_until);
            """)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def add(
        self,
        subject: str,
        predicate: str,
        obj: str,
        valid_from: Optional[str] = None,
        source: str = "chat",
    ) -> dict:
        """Add a fact/relationship triple.

        If an identical active triple already exists, returns it without
        creating a duplicate (idempotent).

        Args:
            subject: The entity (e.g., "Jon", "ProjectX")
            predicate: The relationship (e.g., "works_at", "uses", "prefers")
            obj: The target (e.g., "Microsoft", "Python", "dark mode")
            valid_from: When this became true (ISO format, defaults to now)
            source: Origin of the fact ("chat", "import", "inferred")

        Returns:
            Dict with the triple details and its ID.
        """
        now = self._now()
        valid_from = valid_from or now

        with self._conn() as conn:
            existing = conn.execute(
                """SELECT id FROM triples
                   WHERE subject = ? AND predicate = ? AND object = ?
                   AND valid_until IS NULL""",
                (subject, predicate, obj),
            ).fetchone()

            if existing:
                logger.debug(
                    "Triple already exists (id=%d): %s -[%s]-> %s",
                    existing["id"], subject, predicate, obj,
                )
                return {
                    "status": "already_exists",
                    "id": existing["id"],
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                }

            cursor = conn.execute(
                """INSERT INTO triples
                   (subject, predicate, object, valid_from, source, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (subject, predicate, obj, valid_from, source, now),
            )

            logger.info(
                "Added triple (id=%d): %s -[%s]-> %s (source=%s)",
                cursor.lastrowid, subject, predicate, obj, source,
            )
            return {
                "status": "added",
                "id": cursor.lastrowid,
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "valid_from": valid_from,
            }

    def query(
        self,
        entity: str,
        as_of: Optional[str] = None,
        include_expired: bool = False,
        predicate: Optional[str] = None,
    ) -> list[dict]:
        """Query all facts about an entity (as subject or object).

        Args:
            entity: The entity name to look up.
            as_of: Point-in-time query (ISO format). None = current facts.
            include_expired: If True, also return facts that are no longer valid.
            predicate: Optional filter to a specific relationship type.

        Returns:
            List of matching triples as dicts.
        """
        logger.debug(
            "Querying entity=%s as_of=%s include_expired=%s predicate=%s",
            entity, as_of, include_expired, predicate,
        )

        with self._conn() as conn:
            conditions = ["(t.subject = ? OR t.object = ?)"]
            params: list = [entity, entity]

            if predicate:
                conditions.append("t.predicate = ?")
                params.append(predicate)

            if as_of:
                conditions.append("t.valid_from <= ?")
                params.append(as_of)
                conditions.append(
                    "(t.valid_until IS NULL OR t.valid_until > ?)"
                )
                params.append(as_of)
            elif not include_expired:
                conditions.append("t.valid_until IS NULL")

            where = " AND ".join(conditions)
            rows = conn.execute(
                f"""SELECT id, subject, predicate, object,
                           valid_from, valid_until, source, created_at
                    FROM triples t
                    WHERE {where}
                    ORDER BY valid_from DESC""",
                params,
            ).fetchall()

            results = [dict(row) for row in rows]
            logger.debug("Query returned %d results for entity=%s", len(results), entity)
            return results

    def invalidate(
        self,
        subject: str,
        predicate: str,
        obj: str,
        ended: Optional[str] = None,
    ) -> dict:
        """Mark a fact as no longer valid.

        Doesn't delete the triple; sets valid_until so historical queries
        still find it. Current queries will exclude it.

        Args:
            subject: The entity.
            predicate: The relationship.
            obj: The target.
            ended: When it stopped being true (defaults to now).

        Returns:
            Status dict with count of affected triples.
        """
        ended = ended or self._now()

        with self._conn() as conn:
            cursor = conn.execute(
                """UPDATE triples SET valid_until = ?
                   WHERE subject = ? AND predicate = ? AND object = ?
                   AND valid_until IS NULL""",
                (ended, subject, predicate, obj),
            )

            if cursor.rowcount > 0:
                logger.info(
                    "Invalidated %d triple(s): %s -[%s]-> %s (ended=%s)",
                    cursor.rowcount, subject, predicate, obj, ended,
                )
            else:
                logger.warning(
                    "Invalidate found no active triple: %s -[%s]-> %s",
                    subject, predicate, obj,
                )

            return {
                "status": "invalidated" if cursor.rowcount > 0 else "not_found",
                "affected": cursor.rowcount,
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "ended": ended,
            }

    def timeline(self, entity: str) -> list[dict]:
        """Get the chronological story of an entity.

        Returns all triples (current and expired) involving this entity,
        sorted by valid_from ascending.

        Args:
            entity: The entity name.

        Returns:
            Chronologically sorted list of triples.
        """
        logger.debug("Timeline requested for entity=%s", entity)

        with self._conn() as conn:
            rows = conn.execute(
                """SELECT id, subject, predicate, object,
                          valid_from, valid_until, source, created_at
                   FROM triples
                   WHERE subject = ? OR object = ?
                   ORDER BY valid_from ASC, created_at ASC""",
                (entity, entity),
            ).fetchall()

            results = [dict(row) for row in rows]
            logger.debug("Timeline returned %d entries for entity=%s", len(results), entity)
            return results

    def get_all_active(self, limit: int = 50) -> list[dict]:
        """Get all active (non-expired) facts, ordered by recency.

        Args:
            limit: Maximum number of facts to return.

        Returns:
            List of active triples as compact dicts (subject, predicate, object).
        """
        logger.debug("get_all_active limit=%d", limit)

        with self._conn() as conn:
            rows = conn.execute(
                """SELECT subject, predicate, object, valid_from, source
                   FROM triples
                   WHERE valid_until IS NULL
                   ORDER BY created_at DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()

            results = [dict(row) for row in rows]
            logger.debug("get_all_active returned %d facts", len(results))
            return results

    def stats(self) -> dict:
        """Get overview statistics of the knowledge graph.

        Returns:
            Dict with total triples, active count, entity counts, etc.
        """
        logger.debug("Stats requested")

        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
            active = conn.execute(
                "SELECT COUNT(*) FROM triples WHERE valid_until IS NULL"
            ).fetchone()[0]

            entities = conn.execute(
                """SELECT COUNT(DISTINCT e) FROM (
                       SELECT subject AS e FROM triples
                       UNION
                       SELECT object AS e FROM triples
                   )"""
            ).fetchone()[0]

            predicates = conn.execute(
                "SELECT DISTINCT predicate FROM triples ORDER BY predicate"
            ).fetchall()

            top_entities = conn.execute(
                """SELECT e, COUNT(*) as cnt FROM (
                       SELECT subject AS e FROM triples WHERE valid_until IS NULL
                       UNION ALL
                       SELECT object AS e FROM triples WHERE valid_until IS NULL
                   ) GROUP BY e ORDER BY cnt DESC LIMIT 10"""
            ).fetchall()

            return {
                "total_triples": total,
                "active_triples": active,
                "expired_triples": total - active,
                "unique_entities": entities,
                "predicates": [row["predicate"] for row in predicates],
                "top_entities": [
                    {"entity": row["e"], "fact_count": row["cnt"]}
                    for row in top_entities
                ],
            }

    def delete(self, triple_id: int) -> dict:
        """Permanently delete a triple by ID.

        Args:
            triple_id: The triple's integer ID.

        Returns:
            Status dict.
        """
        with self._conn() as conn:
            cursor = conn.execute(
                "DELETE FROM triples WHERE id = ?", (triple_id,)
            )

            if cursor.rowcount > 0:
                logger.info("Deleted triple id=%d", triple_id)
            else:
                logger.warning("Delete requested for non-existent triple id=%d", triple_id)

            return {
                "status": "deleted" if cursor.rowcount > 0 else "not_found",
                "id": triple_id,
            }
