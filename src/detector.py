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


def annotate_frame(
    frame_bgr: np.ndarray,
    detections: Sequence[Detection],
    location_label: str | None = None,
) -> np.ndarray:
    """Draw bounding boxes, labels, confidence, and optional location banner on a BGR frame."""
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]

    palette = [
        (46, 204, 113),   # emerald
        (52, 152, 219),   # blue
        (241, 196, 15),   # amber
        (231, 76, 60),    # coral
        (155, 89, 182),   # purple
        (26, 188, 156),   # teal
    ]

    for idx, det in enumerate(detections):
        color = palette[idx % len(palette)]
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"{det.item_name} {det.confidence:.0%} ({det.zone_position})"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_y = max(y1, th + baseline + 6)
        cv2.rectangle(
            annotated,
            (x1, text_y - th - baseline - 6),
            (min(width - 1, x1 + tw + 8), text_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, text_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

    if location_label:
        banner = f"Location: {location_label}"
        (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (8, 8), (18 + bw, 18 + bh + 6), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            banner,
            (13, 13 + bh),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def save_snapshot(
    frame_bgr: np.ndarray,
    snapshots_dir: Path = SNAPSHOTS_DIR,
    prefix: str = "scan",
) -> Path:
    """Save an annotated BGR frame to disk and return the saved file path."""
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{stamp}_{uuid4().hex[:6]}.jpg"
    out_path = snapshots_dir / filename
    cv2.imwrite(str(out_path), frame_bgr)
    return out_path


