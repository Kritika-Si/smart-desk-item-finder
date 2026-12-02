# Smart Desk / Lost-Item Finder

An AI-powered desk & room item tracker that detects everyday items (keys, wallet, glasses, phone, charger, or **any custom item** via zero-shot **YOLO-World**), logs sightings with timestamps and locations in **SQLite**, and answers natural-language questions like *"Where did I leave my keys?"*.

## Features
- **Zero-Shot Custom Item Detection (`YOLO-World`)**: Add any item name in the UI (e.g., `earbuds`, `car keys`, `red mug`, `passport`) without retraining a model. Also supports **YOLO11** standard mode.
- **Spatial Frame Awareness**: Records both your named location (`Office Desk`, `Kitchen Counter`, etc.) and the 3x3 frame position (`top-left`, `center`, `bottom-right`, etc.).
- **Visual Memory**: Saves annotated snapshots to `data/snapshots/` so answering *"Where did I leave my keys?"* displays the exact photo showing where the item was spotted.
- **Natural-Language Lookup**: Handles natural phrasing, synonyms (`cellphone` -> `phone`, `eyeglasses` -> `glasses`), and minor spelling typos.
- **Multiple Input Modes**: Upload photos, take browser camera snapshots, or run a live OpenCV webcam monitor with configurable logging cooldowns.

## Project Structure
```text
item detector/
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── src/
│   ├── config.py           # Paths, defaults, and constants
│   ├── database.py         # SQLite persistence for sightings & tracked items
│   ├── detector.py         # YOLO-World / YOLO11 inference & frame annotation
│   └── qa_engine.py        # Natural-language "Where did I leave my...?" engine
└── tests/
    ├── test_database.py
    ├── test_detector.py
    └── test_qa_engine.py
```

## Setup & Run

1. Activate the virtual environment (or create one):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```powershell
   streamlit run app.py
   ```
4. Run unit & integration tests:
   ```powershell
   pytest -v
   ```
