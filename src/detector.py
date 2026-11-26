"""Computer vision detection pipeline using YOLO-World (zero-shot) and YOLO11."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence
from uuid import uuid4

import cv2
import numpy as np

from src.config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_STANDARD_MODEL,
    DEFAULT_WORLD_MODEL,
    SNAPSHOTS_DIR,
)


@dataclass(frozen=True)
class Detection:
    """Single object detected in an image frame."""

    item_name: str
    confidence: float
    bbox: list[float]  # [x1, y1, x2, y2] in pixel coordinates
    zone_position: str


def compute_zone_position(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
) -> str:
    """Map a bounding box center to a 3x3 spatial region label (e.g. 'bottom-right')."""
    if image_width <= 0 or image_height <= 0:
        return "center"

    x1, y1, x2, y2 = bbox[:4]
    cx = ((x1 + x2) / 2.0) / image_width
    cy = ((y1 + y2) / 2.0) / image_height

    if cx < 0.33:
        horiz = "left"
    elif cx > 0.67:
        horiz = "right"
    else:
        horiz = "center"

    if cy < 0.33:
        vert = "top"
    elif cy > 0.67:
        vert = "bottom"
    else:
        vert = "middle"

    if vert == "middle" and horiz == "center":
        return "center"
    return f"{vert}-{horiz}"


