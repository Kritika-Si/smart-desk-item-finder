"""Unit tests for detector utilities and frame annotation."""

from pathlib import Path

import numpy as np

from src.detector import (
    Detection,
    ItemDetector,
    annotate_frame,
    compute_zone_position,
    save_snapshot,
)


def test_compute_zone_position() -> None:
    assert compute_zone_position([10, 10, 50, 50], 300, 300) == "top-left"
    assert compute_zone_position([120, 120, 180, 180], 300, 300) == "center"
    assert compute_zone_position([220, 220, 290, 290], 300, 300) == "bottom-right"
    assert compute_zone_position([120, 10, 180, 50], 300, 300) == "top-center"


def test_annotate_and_save_snapshot(tmp_path: Path) -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        Detection(
            item_name="keys",
            confidence=0.86,
            bbox=[40.0, 50.0, 140.0, 130.0],
            zone_position="middle-left",
        )
    ]
    annotated = annotate_frame(frame, detections, location_label="Office Desk")
    assert annotated.shape == frame.shape
    assert np.any(annotated != 0)

    saved = save_snapshot(annotated, snapshots_dir=tmp_path, prefix="test")
    assert saved.exists()
    assert saved.stat().st_size > 0


def test_detector_class_configuration() -> None:
    detector = ItemDetector(mode="yolo_world", classes=["keys", "wallet"])
    assert detector.model_name == "yolov8s-worldv2.pt"
    assert detector.classes == ["keys", "wallet"]
    detector.set_classes(["keys", "wallet", "red mug"])
    assert detector.classes == ["keys", "wallet", "red mug"]
