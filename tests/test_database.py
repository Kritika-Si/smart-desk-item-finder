"""Unit tests for the SQLite database layer."""

from pathlib import Path

from src.database import Database


def test_default_tracked_items_seeded(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    items = db.get_tracked_items()
    assert "keys" in items
    assert "wallet" in items
    assert "glasses" in items
    assert "phone" in items
    assert "charger" in items


def test_add_and_remove_custom_item(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    assert db.add_tracked_item("car keys") is True
    assert db.add_tracked_item("Car Keys") is False  # case-insensitive duplicate
    assert db.add_tracked_item("   ") is False
    assert "car keys" in db.get_tracked_items()

    assert db.remove_tracked_item("car keys") is True
    assert "car keys" not in db.get_tracked_items()


def test_log_and_query_sightings(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    db.log_sighting(
        item_name="keys",
        confidence=0.81,
        location_label="Kitchen Counter",
        zone_position="top-left",
        bbox=[10, 20, 50, 60],
        detected_at="2026-12-01T10:00:00+00:00",
    )
    db.log_sighting(
        item_name="keys",
        confidence=0.92,
        location_label="Office Desk",
        zone_position="bottom-right",
        bbox=[100, 120, 180, 200],
        detected_at="2026-12-02T05:00:00+00:00",
    )
    db.log_sighting(
        item_name="wallet",
        confidence=0.77,
        location_label="Nightstand",
        zone_position="center",
        bbox=[40, 40, 90, 90],
        detected_at="2026-12-02T04:00:00+00:00",
    )

    last_keys = db.get_last_seen("KEYS")
    assert last_keys is not None
    assert last_keys.location_label == "Office Desk"
    assert last_keys.zone_position == "bottom-right"
    assert len(db.get_item_history("keys")) == 2

    latest_all = db.get_all_latest_sightings()
    assert [s.item_name for s in latest_all] == ["keys", "wallet"]

    search_hits = db.search_sightings("Kitchen")
    assert len(search_hits) == 1
    assert search_hits[0].item_name == "keys"

    assert db.clear_history() == 3
    assert db.get_last_seen("keys") is None
