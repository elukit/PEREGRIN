import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import tempfile
import cv2
import numpy as np
import streamlit as st
import yaml
from src.detector import THREAT_LEVELS, PeregrinDetector

LOGO_PATH = ROOT_DIR / "docs/peregrin-logo.png"
RELEASE_TAG = "v0.3.0-alpha"
THREAT_ORDER = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "IGNORE")

# Shared design tokens with docs/index.html (PEREGRIN field-optics terminal).
THEME_CSS = """
<style>
  :root {
    --pg-bg: #0e110f;
    --pg-surface: #161b18;
    --pg-inset: #0a0d0b;
    --pg-line: #2c3530;
    --pg-line-strong: #4c5c53;
    --pg-amber: #e09f3e;
    --pg-nominal: #38a169;
    --pg-text: #e4e7e5;
    --pg-muted: #9aa59f;
    --pg-dim: #65726b;
    --pg-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
  }

  .stApp {
    background: var(--pg-bg);
  }

  [data-testid="stSidebar"] {
    background: var(--pg-surface);
    border-right: 1px solid var(--pg-line);
  }

  [data-testid="stSidebar"] h2 {
    font-family: var(--pg-mono);
    font-size: 0.7rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--pg-amber);
  }

  [data-testid="stSidebar"] label p {
    font-family: var(--pg-mono);
    font-size: 0.66rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--pg-muted);
  }

  .peregrin-hud {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    background: var(--pg-surface);
    border: 1px solid var(--pg-line);
    border-left: 3px solid var(--pg-amber);
    border-radius: 3px;
    padding: 0.5rem 0.75rem;
    font-family: var(--pg-mono);
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--pg-text);
  }

  .peregrin-hud-brand {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-weight: 700;
  }

  .peregrin-pulse {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--pg-nominal);
    animation: peregrin-pulse 2.4s infinite;
  }

  @keyframes peregrin-pulse {
    0% {
      box-shadow: 0 0 0 0 rgba(56, 161, 105, 0.55);
    }
    70% {
      box-shadow: 0 0 0 8px rgba(56, 161, 105, 0);
    }
    100% {
      box-shadow: 0 0 0 0 rgba(56, 161, 105, 0);
    }
  }

  .peregrin-dim {
    color: var(--pg-dim);
    font-weight: 500;
  }

  h1 {
    font-family: var(--pg-mono) !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--pg-text) !important;
    border-left: 3px solid var(--pg-amber);
    padding-left: 0.8rem;
    margin-bottom: 0.35rem !important;
  }

  [data-testid="stMetric"] {
    background: var(--pg-inset);
    border: 1px solid var(--pg-line);
    border-radius: 3px;
    padding: 0.7rem 0.8rem;
  }

  [data-testid="stMetricLabel"] p {
    font-family: var(--pg-mono);
    font-size: 0.62rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--pg-muted);
  }

  [data-testid="stMetricValue"] {
    font-family: var(--pg-mono);
    color: var(--pg-amber);
  }

  .peregrin-legend {
    margin-top: 1.2rem;
    padding-top: 0.8rem;
    border-top: 1px solid var(--pg-line);
  }

  .peregrin-legend-title {
    font-family: var(--pg-mono);
    font-size: 0.6rem;
    letter-spacing: 0.14em;
    color: var(--pg-dim);
    margin-bottom: 0.5rem;
  }

  .peregrin-chip {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-family: var(--pg-mono);
    font-size: 0.68rem;
    padding: 0.16rem 0;
  }

  .peregrin-swatch {
    width: 10px;
    height: 10px;
    border-radius: 2px;
    flex: 0 0 auto;
  }

  .peregrin-chip-threat {
    min-width: 4.6rem;
    font-weight: 700;
    letter-spacing: 0.08em;
  }

  .peregrin-chip-class {
    color: var(--pg-muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }
</style>
"""


def _bgr_to_hex(color) -> str:
    """Convert an OpenCV BGR tuple into a CSS hex colour."""
    b, g, r = (int(c) for c in color)
    return f"#{r:02X}{g:02X}{b:02X}"


def threat_legend_html() -> str:
    """Render the detector's THREAT_LEVELS table as HUD chips."""

    def _rank(item):
        level = item[1][0]
        return THREAT_ORDER.index(level) if level in THREAT_ORDER else len(THREAT_ORDER)

    chips = "".join(
        f'<div class="peregrin-chip">'
        f'<span class="peregrin-swatch" style="background:{_bgr_to_hex(color)}"></span>'
        f'<span class="peregrin-chip-threat" style="color:{_bgr_to_hex(color)}">{level}</span>'
        f'<span class="peregrin-chip-class">{label}</span>'
        f"</div>"
        for label, (level, color) in sorted(THREAT_LEVELS.items(), key=_rank)
    )
    return (
        '<div class="peregrin-legend">'
        '<div class="peregrin-legend-title">THREAT TAXONOMY // src/detector.py</div>'
        f"{chips}</div>"
    )


st.set_page_config(
    page_title="PEREGRIN Tactical Console",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
)
st.markdown(THEME_CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="peregrin-hud">'
    '<span class="peregrin-hud-brand"><span class="peregrin-pulse"></span>'
    'PEREGRIN <span class="peregrin-dim">// COUNTER-UAS OPTICAL DETECTION</span></span>'
    f'<span class="peregrin-dim">{RELEASE_TAG} · YOLO26n @ 960px · AIR-GAPPED</span>'
    "</div>",
    unsafe_allow_html=True,
)
st.title("Counter-UAS Aerial Detection Console")
st.caption(
    "Pipeline: detect (YOLO26n @ 960px) → track (ByteTrack IDs) → triage (THREAT_LEVELS) → review. "
    "Inference stays on the local CUDA device with automatic CPU fallback."
)

# Sidebar Controls
if LOGO_PATH.exists():
    st.sidebar.image(str(LOGO_PATH), width=136)
st.sidebar.header("Model & Sensor Configuration")
models_dir = ROOT_DIR / "models"
CONFIG_PATH = ROOT_DIR / "configs/default.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

# label -> path. The sidebar only ever shows the bare checkpoint file name, so
# the console never exposes the host's absolute directory layout.
weight_options = (
    {p.name: p for p in sorted(models_dir.glob("*.pt")) if p.is_file()}
    if models_dir.exists()
    else {}
)

configured_path = ROOT_DIR / cfg["model"]["weights"]
default_name = configured_path.name if configured_path.is_file() else None
if default_name is None:
    default_name = next(iter(weight_options), None)
elif default_name not in weight_options:
    weight_options[default_name] = configured_path

if default_name is None:
    st.sidebar.error("No model weights found in models/.")
    st.stop()

weight_names = sorted(weight_options)
selected_name = st.sidebar.selectbox(
    "Model Weights",
    weight_names,
    index=weight_names.index(default_name),
)
selected_weight = str(weight_options[selected_name])
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05)
mode = st.sidebar.radio("Input Source", ["Image Upload", "Video File", "Live Webcam"])
st.sidebar.markdown(threat_legend_html(), unsafe_allow_html=True)


@st.cache_resource
def load_detector(weight_path: str):
    return PeregrinDetector(config_path=str(CONFIG_PATH), weights_path=weight_path)


detector = load_detector(selected_weight)

if mode == "Image Upload":
    uploaded = st.file_uploader(
        "Upload Aerial Image", type=["jpg", "jpeg", "png", "webp"]
    )
    if uploaded:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        annotated, detections, fps = detector.process_frame(
            frame, conf_override=conf_thresh
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
        with col2:
            st.metric("Inference Speed", f"{fps:.1f} FPS")
            st.metric("Detected Targets", len(detections))
            st.dataframe(detections, width="stretch")

elif mode == "Video File":
    uploaded_vid = st.file_uploader(
        "Upload Surveillance Video", type=["mp4", "avi", "mov", "mkv"]
    )
    if uploaded_vid and st.button("Run Detection"):
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_vid.read())
        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()
        stats_box = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            annotated, detections, fps = detector.process_frame(
                frame, conf_override=conf_thresh
            )
            stframe.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
            stats_box.caption(
                f"Speed: {fps:.1f} FPS | Active Tracks: {len(detections)}"
            )
        cap.release()

elif mode == "Live Webcam":
    run_cam = st.toggle("Start Camera Feed")
    stframe = st.empty()
    if run_cam:
        cap = cv2.VideoCapture(0)
        while run_cam and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.error("Unable to read from camera index 0.")
                break
            annotated, _, _ = detector.process_frame(frame, conf_override=conf_thresh)
            stframe.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
        cap.release()