"""Natural-language query engine for answering 'Where did I leave my ...?'."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from src.database import Database, Sighting

# Common everyday synonyms mapped to canonical item names or search candidates.
ITEM_SYNONYMS: dict[str, list[str]] = {
    "key": ["keys", "keychain", "car keys", "house keys"],
    "keys": ["keys", "key", "car keys", "house keys", "keychain"],
    "car key": ["car keys", "keys"],
    "house key": ["house keys", "keys"],
    "mobile": ["phone", "cell phone", "smartphone"],
    "cell": ["phone", "cell phone"],
    "cellphone": ["phone", "cell phone"],
    "smartphone": ["phone", "smartphone"],
    "iphone": ["phone", "iphone"],
    "android": ["phone", "android"],
    "eyeglasses": ["glasses", "eyeglasses"],
    "spectacles": ["glasses", "spectacles"],
    "sunglasses": ["glasses", "sunglasses"],
    "shades": ["glasses", "sunglasses"],
    "specs": ["glasses", "specs"],
    "earbuds": ["earbuds", "headphones", "airpods"],
    "airpods": ["airpods", "earbuds", "headphones"],
    "earphones": ["earphones", "earbuds", "headphones"],
    "headset": ["headphones", "headset"],
    "cable": ["charger", "charging cable", "usb cable"],
    "adapter": ["charger", "power adapter"],
    "powerbank": ["power bank", "charger"],
    "coffee": ["mug", "coffee mug", "cup"],
    "cup": ["mug", "cup"],
    "wristwatch": ["watch", "smartwatch"],
    "smartwatch": ["smartwatch", "watch"],
    "bag": ["backpack", "bag"],
    "rucksack": ["backpack"],
}

STOP_WORDS = {
    "where",
    "did",
    "i",
    "leave",
    "put",
    "place",
    "my",
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "have",
    "you",
    "seen",
    "see",
    "find",
    "locate",
    "when",
    "last",
    "time",
    "saw",
    "what",
    "happened",
    "to",
    "can",
    "anyone",
    "tell",
    "me",
    "about",
    "on",
    "in",
    "at",
    "of",
    "for",
    "please",
    "hey",
    "check",
    "look",
    "show",
    "their",
    "there",
}

OVERVIEW_PATTERNS = (
    "everything",
    "all items",
    "what items",
    "what is on",
    "what's on",
    "inventory",
    "list all",
    "show all",
    "summary",
)


@dataclass(frozen=True)
class QueryAnswer:
    """Structured answer returned for a user's item lookup question."""

    answer_text: str
    matched_items: list[str]
    sightings: list[Sighting]
    primary_sighting: Sighting | None


class ItemQueryEngine:
    """Resolves natural-language questions against the SQLite sighting log."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def answer(self, question: str) -> QueryAnswer:
        """Answer a natural-language question like 'Where did I leave my keys?'."""
        cleaned = question.strip()
        if not cleaned:
            return QueryAnswer(
                answer_text="Ask me something like **\"Where did I leave my keys?\"** or type an item name.",
                matched_items=[],
                sightings=[],
                primary_sighting=None,
            )

        lowered = cleaned.lower()

        # Handle overview / inventory queries.
        if any(pat in lowered for pat in OVERVIEW_PATTERNS):
            latest = self.db.get_all_latest_sightings()
            if not latest:
                return QueryAnswer(
                    answer_text="I haven't logged any items yet. Scan a photo or start the webcam to begin tracking!",
                    matched_items=[],
                    sightings=[],
                    primary_sighting=None,
                )
            lines = ["Here is the latest sighting for each item I've seen:"]
            for s in latest:
                rel = format_relative_time(s.detected_at)
                lines.append(
                    f"- **{s.item_name}**: **{s.location_label}** ({s.zone_position}) — {rel}"
                )
            return QueryAnswer(
                answer_text="\n".join(lines),
                matched_items=[s.item_name for s in latest],
                sightings=latest,
                primary_sighting=latest[0],
            )

        known_items = self.db.get_known_item_names()
        candidates = self._extract_candidate_items(lowered, known_items)

        # Look up sightings for matched items.
        matched_sightings: list[Sighting] = []
        matched_names: list[str] = []
        seen_ids: set[int] = set()

        for item in candidates:
            history = self.db.get_item_history(item, limit=5)
            if history:
                matched_names.append(history[0].item_name)
                for s in history:
                    if s.id not in seen_ids:
                        seen_ids.add(s.id)
                        matched_sightings.append(s)

        # Fallback: substring search in item names or location labels.
        if not matched_sightings:
            tokens = _meaningful_tokens(lowered)
            for token in tokens:
                hits = self.db.search_sightings(token, limit=5)
                for s in hits:
                    if s.id not in seen_ids:
                        seen_ids.add(s.id)
                        matched_sightings.append(s)
                        if s.item_name not in matched_names:
                            matched_names.append(s.item_name)

        if not matched_sightings:
            target_label = ", ".join(candidates) if candidates else "that item"
            return QueryAnswer(
                answer_text=(
                    f"I don't have any recorded sightings for **{target_label}** yet.\n\n"
                    "Try scanning a photo or pointing the webcam at your desk — and if it's a custom item, "
                    "add its name in the sidebar so YOLO-World looks for it."
                ),
                matched_items=candidates,
                sightings=[],
                primary_sighting=None,
            )

        matched_sightings.sort(key=lambda s: (s.detected_at, s.id), reverse=True)
        primary = matched_sightings[0]
        rel_time = format_relative_time(primary.detected_at)
        local_time = format_local_time(primary.detected_at)

        answer_lines = [
            f"Your **{primary.item_name}** was last seen at **{primary.location_label}** "
            f"({primary.zone_position} of the frame) **{rel_time}** (`{local_time}`, "
            f"{primary.confidence:.0%} confidence)."
        ]

        if len(matched_sightings) > 1:
            answer_lines.append("")
            answer_lines.append("Earlier sightings:")
            for prev in matched_sightings[1:4]:
                answer_lines.append(
                    f"- **{prev.item_name}** at **{prev.location_label}** ({prev.zone_position}) "
                    f"— {format_relative_time(prev.detected_at)}"
                )

        return QueryAnswer(
            answer_text="\n".join(answer_lines),
            matched_items=matched_names or [primary.item_name],
            sightings=matched_sightings,
            primary_sighting=primary,
        )

    def _extract_candidate_items(self, lowered_question: str, known_items: list[str]) -> list[str]:
        """Match known items, synonyms, singular/plural forms, or close typos."""
        norm_to_original = {" ".join(k.lower().split()): k for k in known_items}
        found: list[str] = []

        # 1. Exact multi-word or single-word match against known items (longest first).
        for norm in sorted(norm_to_original.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(norm)}\b", lowered_question):
                found.append(norm_to_original[norm])

        # 2. Check meaningful tokens against synonyms, singular/plural, and fuzzy match.
        tokens = _meaningful_tokens(lowered_question)
        for idx, token in enumerate(tokens):
            phrases = [token]
            if idx + 1 < len(tokens):
                phrases.append(f"{token} {tokens[idx + 1]}")

            for phrase in phrases:
                # Direct singular/plural check
                variants = {phrase, phrase.rstrip("s"), f"{phrase}s", f"{phrase}es"}
                variants.update(ITEM_SYNONYMS.get(phrase, []))
                for variant in variants:
                    if variant in norm_to_original and norm_to_original[variant] not in found:
                        found.append(norm_to_original[variant])

            # Fuzzy match for minor spelling typos (e.g. 'wallte' -> 'wallet')
            if not found and len(token) >= 3:
                close = difflib.get_close_matches(
                    token, list(norm_to_original.keys()), n=1, cutoff=0.75
                )
                for match in close:
                    if norm_to_original[match] not in found:
                        found.append(norm_to_original[match])

        if not found and tokens:
            found.append(" ".join(tokens))

        return found


def _meaningful_tokens(lowered_text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", lowered_text)
    return [w for w in words if w not in STOP_WORDS]


def format_relative_time(iso_timestamp: str, now: datetime | None = None) -> str:
    """Format an ISO-8601 timestamp as a human-friendly relative duration."""
    dt = _parse_iso(iso_timestamp)
    current = now or datetime.now(timezone.utc)
    delta_seconds = max(0, int((current - dt).total_seconds()))

    if delta_seconds < 15:
        return "just now"
    if delta_seconds < 60:
        return f"{delta_seconds} seconds ago"
    minutes = delta_seconds // 60
    if minutes < 60:
        unit = "minute" if minutes == 1 else "minutes"
        return f"{minutes} {unit} ago"
    hours = minutes // 60
    if hours < 24:
        unit = "hour" if hours == 1 else "hours"
        return f"{hours} {unit} ago"
    days = hours // 24
    unit = "day" if days == 1 else "days"
    return f"{days} {unit} ago"


def format_local_time(iso_timestamp: str) -> str:
    """Format an ISO-8601 timestamp into readable local date/time."""
    dt = _parse_iso(iso_timestamp).astimezone()
    return dt.strftime("%Y-%m-%d %I:%M %p")


def _parse_iso(iso_timestamp: str) -> datetime:
    dt = datetime.fromisoformat(iso_timestamp)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt
