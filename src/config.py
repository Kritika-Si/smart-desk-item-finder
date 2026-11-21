"""Configuration constants and paths for the Smart Desk / Lost-Item Finder."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
DB_PATH = DATA_DIR / "item_finder.db"

DEFAULT_ITEMS: list[str] = [
    "keys",
    "wallet",
    "glasses",
    "phone",
    "charger",
    "headphones",
    "watch",
    "mug",
    "notebook",
    "backpack",
]

DEFAULT_LOCATIONS: list[str] = [
    "Office Desk",
    "Entryway Table",
    "Kitchen Counter",
    "Living Room Table",
    "Nightstand",
    "Workbench",
]

DEFAULT_WORLD_MODEL = "yolov8s-worldv2.pt"
DEFAULT_STANDARD_MODEL = "yolo11n.pt"
DEFAULT_CONFIDENCE = 0.25
LIVE_LOG_COOLDOWN_SECONDS = 15
