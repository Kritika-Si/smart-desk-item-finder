"""SQLite persistence layer for item sightings and custom tracked items."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from src.config import DB_PATH, DEFAULT_ITEMS


@dataclass(frozen=True)
class Sighting:
    """Represents a logged detection of an everyday item."""

    id: int
    item_name: str
    confidence: float
    location_label: str
    zone_position: str
    bbox: list[float]
    image_path: str | None
    source: str
    detected_at: str


class Database:
    """Manages SQLite storage for item sightings and user-defined item classes."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_default_items()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_name TEXT NOT NULL,
                    item_name_norm TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    location_label TEXT NOT NULL,
                    zone_position TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    image_path TEXT,
                    source TEXT NOT NULL,
                    detected_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sightings_item_time
                    ON sightings (item_name_norm, detected_at DESC);

                CREATE INDEX IF NOT EXISTS idx_sightings_time
                    ON sightings (detected_at DESC);

                CREATE TABLE IF NOT EXISTS tracked_items (
                    name TEXT PRIMARY KEY,
                    name_norm TEXT NOT NULL UNIQUE,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _seed_default_items(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM tracked_items").fetchone()[0]
            if count == 0:
                now = _utc_now_iso()
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO tracked_items (name, name_norm, is_default, created_at)
                    VALUES (?, ?, 1, ?)
                    """,
                    [(item, _normalize_name(item), now) for item in DEFAULT_ITEMS],
                )

    def get_tracked_items(self) -> list[str]:
        """Return all configured item names in insertion order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name FROM tracked_items ORDER BY is_default DESC, created_at ASC, name ASC"
            ).fetchall()
        return [row["name"] for row in rows]

    def add_tracked_item(self, name: str) -> bool:
        """Add a custom item class for zero-shot detection. Returns True if newly added."""
        cleaned = " ".join(name.strip().split())
        if not cleaned:
            return False
        norm = _normalize_name(cleaned)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM tracked_items WHERE name_norm = ?", (norm,)
            ).fetchone()
            if existing:
                return False
            conn.execute(
                """
                INSERT INTO tracked_items (name, name_norm, is_default, created_at)
                VALUES (?, ?, 0, ?)
                """,
                (cleaned, norm, _utc_now_iso()),
            )
        return True

    def remove_tracked_item(self, name: str) -> bool:
        """Remove an item from the tracked list. Returns True if a row was removed."""
        norm = _normalize_name(name)
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM tracked_items WHERE name_norm = ?", (norm,)
            )
            return cur.rowcount > 0

    def reset_tracked_items_to_defaults(self) -> None:
        """Restore tracked items to the default everyday item list."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM tracked_items")
            conn.executemany(
                """
                INSERT INTO tracked_items (name, name_norm, is_default, created_at)
                VALUES (?, ?, 1, ?)
                """,
                [(item, _normalize_name(item), now) for item in DEFAULT_ITEMS],
            )

    def log_sighting(
        self,
        item_name: str,
        confidence: float,
        location_label: str,
        zone_position: str,
        bbox: Iterable[float],
        image_path: str | None = None,
        source: str = "upload",
        detected_at: str | None = None,
    ) -> int:
        """Persist a single item detection event and return its row ID."""
        cleaned_item = " ".join(item_name.strip().split())
        timestamp = detected_at or _utc_now_iso()
        bbox_list = [round(float(v), 2) for v in bbox]
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sightings (
                    item_name,
                    item_name_norm,
                    confidence,
                    location_label,
                    zone_position,
                    bbox_json,
                    image_path,
                    source,
                    detected_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cleaned_item,
                    _normalize_name(cleaned_item),
                    float(confidence),
                    location_label.strip() or "Unspecified Location",
                    zone_position,
                    json.dumps(bbox_list),
                    image_path,
                    source,
                    timestamp,
                ),
            )
            return int(cur.lastrowid)

    def get_last_seen(self, item_name: str) -> Sighting | None:
        """Return the most recent sighting for an exact normalized item name."""
        norm = _normalize_name(item_name)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM sightings
                WHERE item_name_norm = ?
                ORDER BY detected_at DESC, id DESC
                LIMIT 1
                """,
                (norm,),
            ).fetchone()
        return _row_to_sighting(row) if row else None

    def get_item_history(self, item_name: str, limit: int = 20) -> list[Sighting]:
        """Return recent sightings for a specific item, newest first."""
        norm = _normalize_name(item_name)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM sightings
                WHERE item_name_norm = ?
                ORDER BY detected_at DESC, id DESC
                LIMIT ?
                """,
                (norm, limit),
            ).fetchall()
        return [_row_to_sighting(r) for r in rows]

    def get_all_latest_sightings(self) -> list[Sighting]:
        """Return the latest sighting for every distinct item ever logged."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*
                FROM sightings s
                INNER JOIN (
                    SELECT item_name_norm, MAX(id) AS max_id
                    FROM sightings
                    WHERE (item_name_norm, detected_at) IN (
                        SELECT item_name_norm, MAX(detected_at)
                        FROM sightings
                        GROUP BY item_name_norm
                    )
                    GROUP BY item_name_norm
                ) latest
                ON s.id = latest.max_id
                ORDER BY s.detected_at DESC, s.id DESC
                """
            ).fetchall()
        return [_row_to_sighting(r) for r in rows]

    def get_recent_sightings(self, limit: int = 100) -> list[Sighting]:
        """Return the most recent sightings across all items."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM sightings
                ORDER BY detected_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_to_sighting(r) for r in rows]

    def search_sightings(self, term: str, limit: int = 25) -> list[Sighting]:
        """Substring search across item names and location labels."""
        pattern = f"%{_normalize_name(term)}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM sightings
                WHERE item_name_norm LIKE ? OR LOWER(location_label) LIKE ?
                ORDER BY detected_at DESC, id DESC
                LIMIT ?
                """,
                (pattern, pattern, limit),
            ).fetchall()
        return [_row_to_sighting(r) for r in rows]

    def get_known_item_names(self) -> list[str]:
        """Return distinct item names seen in sightings plus all tracked items."""
        with self._connect() as conn:
            seen_rows = conn.execute(
                "SELECT DISTINCT item_name FROM sightings"
            ).fetchall()
        tracked = self.get_tracked_items()
        seen_by_norm = {_normalize_name(r["item_name"]): r["item_name"] for r in seen_rows}
        merged: dict[str, str] = {_normalize_name(item): item for item in tracked}
        for norm, original in seen_by_norm.items():
            merged.setdefault(norm, original)
        return list(merged.values())

    def clear_history(self) -> int:
        """Delete all logged sightings and return the number of deleted rows."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sightings")
            return cur.rowcount


def _normalize_name(name: str) -> str:
    return " ".join(name.strip().lower().split())


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_sighting(row: sqlite3.Row) -> Sighting:
    return Sighting(
        id=int(row["id"]),
        item_name=str(row["item_name"]),
        confidence=float(row["confidence"]),
        location_label=str(row["location_label"]),
        zone_position=str(row["zone_position"]),
        bbox=json.loads(row["bbox_json"]),
        image_path=row["image_path"],
        source=str(row["source"]),
        detected_at=str(row["detected_at"]),
    )
