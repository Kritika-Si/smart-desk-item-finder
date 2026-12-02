"""Streamlit UI for the Smart Desk / Lost-Item Finder."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_LOCATIONS,
    LIVE_LOG_COOLDOWN_SECONDS,
)
from src.database import Database, Sighting
from src.detector import Detection, ItemDetector, save_snapshot
from src.qa_engine import ItemQueryEngine, format_local_time, format_relative_time

st.set_page_config(
    page_title="Smart Desk / Lost-Item Finder",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource
def get_database() -> Database:
    """Create and cache a single Database instance."""
    return Database()


@st.cache_resource
def get_detector(mode: str) -> ItemDetector:
    """Load and cache the YOLO-World or YOLO11 detector."""
    return ItemDetector(mode=mode)


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL image to an OpenCV BGR numpy array."""
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR numpy array to RGB for display."""
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def log_detections(
    db: Database,
    detections: list[Detection],
    annotated_bgr: np.ndarray,
    location_label: str,
    source: str,
) -> list[int]:
    """Save one annotated snapshot and persist all detections to SQLite."""
    if not detections:
        return []
    snapshot_path = save_snapshot(annotated_bgr, prefix=source)
    row_ids: list[int] = []
    for det in detections:
        row_id = db.log_sighting(
            item_name=det.item_name,
            confidence=det.confidence,
            location_label=location_label,
            zone_position=det.zone_position,
            bbox=det.bbox,
            image_path=str(snapshot_path),
            source=source,
        )
        row_ids.append(row_id)
    return row_ids


def sightings_to_dataframe(sightings: list[Sighting]) -> pd.DataFrame:
    """Convert Sighting records into a readable DataFrame."""
    rows = [
        {
            "Item": s.item_name,
            "Location": s.location_label,
            "Frame Zone": s.zone_position,
            "Confidence": f"{s.confidence:.0%}",
            "When": format_relative_time(s.detected_at),
            "Timestamp": format_local_time(s.detected_at),
            "Source": s.source,
        }
        for s in sightings
    ]
    return pd.DataFrame(rows)


def render_sidebar(db: Database) -> tuple[str, float, str, list[str]]:
    """Render sidebar settings and custom item manager."""
    st.sidebar.header("⚙️ Detector Settings")

    mode_label = st.sidebar.radio(
        "Detection Model",
        options=["YOLO-World Zero-Shot (Custom Items)", "YOLO11 Standard (COCO)"],
        index=0,
        help="YOLO-World lets you detect any custom item name without retraining.",
    )
    mode = "yolo_world" if "YOLO-World" in mode_label else "yolo_standard"

    confidence = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.85,
        value=DEFAULT_CONFIDENCE,
        step=0.05,
    )

    st.sidebar.subheader("📍 Current Camera / Photo Location")
    location_choice = st.sidebar.selectbox(
        "Location Preset",
        options=[*DEFAULT_LOCATIONS, "Custom..."],
        index=0,
    )
    if location_choice == "Custom...":
        location_label = st.sidebar.text_input(
            "Custom Location Name",
            value="Study Table",
        ).strip() or "Study Table"
    else:
        location_label = location_choice

    st.sidebar.divider()
    st.sidebar.subheader("🏷️ Tracked Items (Zero-Shot)")

    with st.sidebar.form("add_item_form", clear_on_submit=True):
        new_item = st.text_input(
            "Add custom item",
            placeholder="e.g., earbuds, car keys, red mug",
        )
        submitted = st.form_submit_button("Add Item", use_container_width=True)
        if submitted:
            if db.add_tracked_item(new_item):
                st.sidebar.success(f"Added '{new_item.strip()}'")
            else:
                st.sidebar.warning("Enter a new non-empty item name.")

    tracked_items = db.get_tracked_items()
    if tracked_items:
        st.sidebar.caption(f"Active classes ({len(tracked_items)}):")
        st.sidebar.write(", ".join(f"`{item}`" for item in tracked_items))

        remove_choice = st.sidebar.selectbox(
            "Remove an item",
            options=["— select —", *tracked_items],
            index=0,
        )
        col_rm, col_rst = st.sidebar.columns(2)
        with col_rm:
            if st.button("Remove", use_container_width=True) and remove_choice != "— select —":
                db.remove_tracked_item(remove_choice)
                st.rerun()
        with col_rst:
            if st.button("Reset Defaults", use_container_width=True):
                db.reset_tracked_items_to_defaults()
                st.rerun()

    return mode, confidence, location_label, tracked_items


def render_ask_tab(db: Database, qa: ItemQueryEngine) -> None:
    """Render the natural-language 'Where did I leave my...?' tab."""
    st.subheader("Ask Where You Left Something")
    st.caption(
        "Ask naturally (e.g., *\"Where did I leave my keys?\"*, *\"Have you seen my glasses?\"*, "
        "or *\"What items are on the desk?\"*)."
    )

    if "ask_query" not in st.session_state:
        st.session_state["ask_query"] = "Where did I leave my keys?"

    quick_items = ["keys", "wallet", "glasses", "phone", "charger", "What items are on my desk?"]
    chip_cols = st.columns(len(quick_items))
    for idx, label in enumerate(quick_items):
        btn_text = label if "?" in label else f"Find {label}"
        if chip_cols[idx].button(btn_text, use_container_width=True, key=f"chip_{idx}"):
            st.session_state["ask_query"] = (
                label if "?" in label else f"Where did I leave my {label}?"
            )

    query_text = st.text_input(
        "Your question",
        key="ask_query",
        placeholder="Where did I leave my keys?",
    )

    result = qa.answer(query_text)
    st.markdown(result.answer_text)

    if result.primary_sighting is not None:
        primary = result.primary_sighting
        col_info, col_img = st.columns([1, 1.4])
        with col_info:
            st.metric("Last Seen Location", primary.location_label)
            st.metric("Frame Position", primary.zone_position)
            st.metric("Last Seen", format_relative_time(primary.detected_at))
            st.caption(
                f"Exact time: `{format_local_time(primary.detected_at)}` | "
                f"Confidence: `{primary.confidence:.0%}` | Source: `{primary.source}`"
            )

        with col_img:
            if primary.image_path and Path(primary.image_path).exists():
                st.image(
                    primary.image_path,
                    caption=f"Last snapshot of {primary.item_name} at {primary.location_label}",
                    use_container_width=True,
                )
            else:
                st.info("No snapshot image is saved on disk for this sighting.")

        if len(result.sightings) > 1:
            with st.expander("Matching Sighting History", expanded=False):
                st.dataframe(
                    sightings_to_dataframe(result.sightings),
                    use_container_width=True,
                    hide_index=True,
                )


def render_scan_tab(
    db: Database,
    detector: ItemDetector,
    confidence: float,
    location_label: str,
    tracked_items: list[str],
) -> None:
    """Render photo upload and camera snapshot detection tab."""
    st.subheader("Scan a Photo or Camera Snapshot")
    input_method = st.radio(
        "Input Source",
        options=["Upload Photo", "Take Camera Snapshot"],
        horizontal=True,
    )
    save_to_db = st.checkbox("Log detected items to SQLite history", value=True)

    pil_img: Image.Image | None = None
    source_tag = "upload"

    if input_method == "Upload Photo":
        uploaded = st.file_uploader(
            "Choose a desk/room photo",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            pil_img = Image.open(uploaded)
            source_tag = "upload"
    else:
        snap = st.camera_input("Capture a snapshot from your webcam")
        if snap is not None:
            pil_img = Image.open(snap)
            source_tag = "camera_snapshot"

    if pil_img is None:
        st.info("Upload an image or take a camera snapshot to detect items.")
        return

    frame_bgr = pil_to_bgr(pil_img)

    if st.button("Run Item Detection", type="primary"):
        with st.spinner("Loading model and scanning frame..."):
            detections, annotated_bgr = detector.detect(
                frame_bgr,
                confidence=confidence,
                classes=tracked_items if detector.mode == "yolo_world" else None,
                location_label=location_label,
            )

        col_orig, col_det = st.columns(2)
        with col_orig:
            st.image(pil_img, caption="Original Image", use_container_width=True)
        with col_det:
            st.image(
                bgr_to_rgb(annotated_bgr),
                caption=f"Detected ({len(detections)} item(s))",
                use_container_width=True,
            )

        if detections:
            if save_to_db:
                log_detections(
                    db=db,
                    detections=detections,
                    annotated_bgr=annotated_bgr,
                    location_label=location_label,
                    source=source_tag,
                )
                st.success(
                    f"Logged {len(detections)} item(s) at **{location_label}** to memory!"
                )
            det_df = pd.DataFrame(
                [
                    {
                        "Item": d.item_name,
                        "Confidence": f"{d.confidence:.0%}",
                        "Frame Position": d.zone_position,
                        "Location": location_label,
                    }
                    for d in detections
                ]
            )
            st.dataframe(det_df, use_container_width=True, hide_index=True)
        else:
            st.warning(
                "No tracked items detected above the confidence threshold. "
                "Try lowering the confidence slider or adding a custom item name in the sidebar."
            )


def render_webcam_tab(
    db: Database,
    detector: ItemDetector,
    confidence: float,
    location_label: str,
    tracked_items: list[str],
) -> None:
    """Render live OpenCV webcam monitoring with cooldown-based SQLite logging."""
    st.subheader("Live Webcam Desk Monitor")
    st.caption(
        "Streams frames from your local webcam, draws live bounding boxes, and logs items "
        "once per cooldown window so the database stays clean."
    )

    col_cam, col_cd, col_toggle = st.columns([1, 1.2, 1])
    with col_cam:
        camera_index = int(st.number_input("Camera Index", min_value=0, max_value=5, value=0))
    with col_cd:
        cooldown_sec = int(
            st.slider(
                "Logging Cooldown (seconds)",
                min_value=3,
                max_value=60,
                value=LIVE_LOG_COOLDOWN_SECONDS,
            )
        )
    with col_toggle:
        st.write("")
        run_live = st.toggle("Enable Live Webcam", value=False)

    frame_placeholder = st.empty()
    status_placeholder = st.empty()

    if not run_live:
        st.info("Toggle **Enable Live Webcam** above to start continuous detection.")
        return

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        st.error(
            f"Could not open webcam at index `{camera_index}`. "
            "Check that a camera is connected and not in use by another app, "
            "or use the **Scan Photo / Camera** tab instead."
        )
        return

    last_logged_at: dict[tuple[str, str], float] = {}
    try:
        while run_live:
            ok, frame_bgr = cap.read()
            if not ok:
                status_placeholder.warning("Failed to read frame from webcam.")
                break

            detections, annotated_bgr = detector.detect(
                frame_bgr,
                confidence=confidence,
                classes=tracked_items if detector.mode == "yolo_world" else None,
                location_label=location_label,
            )

            now = time.monotonic()
            to_log: list[Detection] = []
            for det in detections:
                key = (det.item_name.lower(), location_label.lower())
                prev_t = last_logged_at.get(key, -1e9)
                if now - prev_t >= cooldown_sec:
                    to_log.append(det)
                    last_logged_at[key] = now

            if to_log:
                log_detections(
                    db=db,
                    detections=to_log,
                    annotated_bgr=annotated_bgr,
                    location_label=location_label,
                    source="webcam_live",
                )

            frame_placeholder.image(
                bgr_to_rgb(annotated_bgr),
                caption=f"Live feed — {location_label} ({len(detections)} detected)",
                use_container_width=True,
            )
            if detections:
                summary = ", ".join(f"{d.item_name} ({d.confidence:.0%})" for d in detections)
                status_placeholder.success(f"Seeing: {summary}")
            else:
                status_placeholder.info("Scanning... no tracked items in view.")

            time.sleep(0.05)
    finally:
        cap.release()


def render_history_tab(db: Database) -> None:
    """Render latest-per-item summary and full searchable timeline."""
    st.subheader("Tracked Inventory & Sighting Timeline")

    latest = db.get_all_latest_sightings()
    if latest:
        st.markdown("#### Latest Sighting Per Item")
        st.dataframe(
            sightings_to_dataframe(latest),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No sightings recorded yet.")

    st.divider()
    col_search, col_clear = st.columns([3, 1])
    with col_search:
        filter_text = st.text_input(
            "Filter history by item or location",
            placeholder="e.g., keys or Office Desk",
        )
    with col_clear:
        st.write("")
        st.write("")
        if st.button("Clear All History", use_container_width=True):
            deleted = db.clear_history()
            st.success(f"Cleared {deleted} sighting(s).")
            st.rerun()

    records = db.search_sightings(filter_text, limit=100) if filter_text.strip() else db.get_recent_sightings(limit=100)
    if records:
        st.markdown(f"#### Recent Sightings ({len(records)})")
        st.dataframe(
            sightings_to_dataframe(records),
            use_container_width=True,
            hide_index=True,
        )


def main() -> None:
    st.title("🔎 Smart Desk / Lost-Item Finder")
    st.caption(
        "Zero-shot everyday item detection with YOLO-World + SQLite memory + natural-language lookup."
    )

    db = get_database()
    qa = ItemQueryEngine(db)
    mode, confidence, location_label, tracked_items = render_sidebar(db)
    detector = get_detector(mode)
    if mode == "yolo_world":
        detector.set_classes(tracked_items)

    tab_ask, tab_scan, tab_live, tab_history = st.tabs(
        [
            "🔍 Ask / Find Item",
            "📸 Scan Photo / Camera",
            "🎥 Live Webcam",
            "📋 Inventory & History",
        ]
    )

    with tab_ask:
        render_ask_tab(db, qa)

    with tab_scan:
        render_scan_tab(db, detector, confidence, location_label, tracked_items)

    with tab_live:
        render_webcam_tab(db, detector, confidence, location_label, tracked_items)

    with tab_history:
        render_history_tab(db)


if __name__ == "__main__":
    main()
