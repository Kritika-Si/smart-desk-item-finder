"""Unit tests for natural-language 'Where did I leave my...?' query engine."""

from datetime import datetime, timezone
from pathlib import Path

from src.database import Database
from src.qa_engine import ItemQueryEngine, format_relative_time


def test_answer_finds_item_with_synonym_and_plural(tmp_path: Path) -> None:
    db = Database(tmp_path / "qa.db")
    db.log_sighting(
        item_name="keys",
        confidence=0.88,
        location_label="Entryway Table",
        zone_position="top-right",
        bbox=[200, 10, 260, 70],
        detected_at="2026-12-02T05:00:00+00:00",
    )
    db.log_sighting(
        item_name="phone",
        confidence=0.95,
        location_label="Office Desk",
        zone_position="center",
        bbox=[100, 100, 200, 200],
        detected_at="2026-12-02T05:10:00+00:00",
    )

    qa = ItemQueryEngine(db)

    ans_keys = qa.answer("Where did I leave my key?")
    assert ans_keys.primary_sighting is not None
    assert ans_keys.primary_sighting.location_label == "Entryway Table"
    assert "Entryway Table" in ans_keys.answer_text

    ans_phone = qa.answer("Have you seen my cellphone?")
    assert ans_phone.primary_sighting is not None
    assert ans_phone.primary_sighting.item_name == "phone"
    assert "Office Desk" in ans_phone.answer_text


def test_answer_overview_and_missing_item(tmp_path: Path) -> None:
    db = Database(tmp_path / "qa_overview.db")
    db.log_sighting(
        item_name="glasses",
        confidence=0.79,
        location_label="Nightstand",
        zone_position="middle-left",
        bbox=[10, 80, 90, 140],
    )
    qa = ItemQueryEngine(db)

    overview = qa.answer("What items are on my desk?")
    assert overview.primary_sighting is not None
    assert "glasses" in overview.answer_text

    missing = qa.answer("Where is my passport?")
    assert missing.primary_sighting is None
    assert "haven't" in missing.answer_text.lower() or "don't have" in missing.answer_text.lower()


def test_format_relative_time() -> None:
    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
    assert format_relative_time("2026-12-02T11:59:55+00:00", now=now) == "just now"
    assert format_relative_time("2026-12-02T11:55:00+00:00", now=now) == "5 minutes ago"
    assert format_relative_time("2026-12-02T10:00:00+00:00", now=now) == "2 hours ago"
