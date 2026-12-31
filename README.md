# PEREGRIN

**PEREGRIN** is an offline-capable Counter-Unmanned Aerial System (C-UAS) detection, multi-object tracking, and threat-classification pipeline built on Ultralytics YOLO (`yolo26n`), OpenCV, and Streamlit.

- **Interactive Tactical Console & Dossier (GitHub Pages):** [https://elukit.github.io/PEREGRIN/](https://elukit.github.io/PEREGRIN/)
- **Current Release:** `v0.3.0-alpha` (`models/peregrin_v0.3-alpha.pt`)

---

## Key Capabilities

- **5-Class Aerial Target Detection:** Real-time inference across `drone`, `bird`, `airplane`, `helicopter`, and `missile`.
- **High-Resolution Small-Target Sensitivity (`960px`):** Fine-tuned on 51,032 unified aerial frames (including 10,000 long-range DUT Anti-UAV samples); `v0.3.0-alpha` adds a DUT-hardened fine-tune that lifts drone recall to `0.723`.
- **Persistent Multi-Target Tracking & Threat Triage:** Integrated ByteTrack ID persistence with automated threat severity tagging (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `IGNORE`).
- **Offline Tactical Console:** Local Streamlit dashboard supporting static imagery, recorded surveillance video, and live webcam feeds with dynamic confidence tuning and checkpoint switching.
- **Modular Training & Verification Pipeline:** Unified dataset schema, YAML-driven training configurations, and automated `pytest` verification.

---

## Benchmark Performance (`v0.3.0-alpha`)

`v0.3.0-alpha` is a DUT-hardened fine-tune of `v0.2.0-alpha` (`yolo26n`, `25` epochs, `imgsz=960`, `batch=2`, cosine LR; run directory `runs/detect/peregrin_v03_dut`). Every figure below was re-measured on the same held-out validation split (**9,248 images / 14,527 instances** at `960px`) as `v0.1.0-alpha` and `v0.2.0-alpha`, so the three checkpoints are directly comparable:

| Class           | Precision (`P`) | Recall (`R`) |  `mAP50`  | `mAP50-95` | `mAP50` vs `v0.2` |
| :-------------- | :-------------: | :----------: | :-------: | :--------: | :---------------: |
| **All Classes** |    **0.858**    |  **0.781**   | **0.834** | **0.560**  |   **`-0.017`**    |
| **Drone**       |    **0.904**    |  **0.723**   | **0.766** | **0.505**  |   **`+0.003`**    |
| **Airplane**    |      0.901      |    0.889     |   0.925   |   0.784    |     `-0.008`      |
| **Helicopter**  |      0.919      |    0.982     |   0.977   |   0.738    |     `-0.008`      |
| **Missile**     |      0.819      |    0.747     |   0.836   |   0.476    |     `-0.032`      |
| **Bird**        |      0.747      |    0.563     |   0.663   |   0.297    |     `-0.043`      |

### Checkpoint Comparison (same validation split)

| Checkpoint     | Input | Drone recall | Drone `mAP50` | Drone `mAP50-95` | All `mAP50` |
| :------------- | :---: | :----------: | :-----------: | :--------------: | :---------: |
| `v0.1.0-alpha` |  640  |    0.602     |     0.662     |   not recorded   |    0.830    |
| `v0.2.0-alpha` |  960  |    0.705     |     0.763     |      0.497       |  **0.851**  |
| `v0.3.0-alpha` |  960  |  **0.723**   |   **0.766**   |    **0.505**     |    0.834    |

- **Drone Recall (mission class):** `0.602` (`v0.1.0-alpha`) to `0.705` (`v0.2.0-alpha`) to **`0.723`** (`v0.3.0-alpha`) — a `+20.1%` relative gain over the baseline.
- **Known Trade-off:** `v0.3.0-alpha` buys drone recall and drone box quality at the cost of overall `mAP50` (`0.851` to `0.834`) and bird/missile recall (`0.644` to `0.563` bird, `0.807` to `0.747` missile). `v0.2.0-alpha` remains in `models/` and is the better choice when bird discrimination matters more than micro-UAV recall; switch with `weights_path` in `src/detector.py` or the console checkpoint selector.
- **Inference Speed:** `93.1 ms` per `960px` frame on CPU (20-core host, validation loop, `v0.3.0-alpha`). GPU latency for `v0.3.0-alpha` was not re-measured because the CUDA driver was unavailable on the release host; `v0.2.0-alpha` measured `4.2 ms` per frame on an RTX 3050 Ti.
- **Model Footprint:** `5.3 MB` (`models/peregrin_v0.3-alpha.pt`, `2.39M` params)

---

## Project Structure

```text
PEREGRIN/
├── configs/
│   └── default.yaml              # Model, training, class schema, and video parameters
├── dashboard/
│   └── app.py                    # Local Streamlit tactical surveillance console
├── datasets/
│   └── aerial/unified/           # Unified YOLO train/val/test images, labels, and data.yaml
├── docs/
│   ├── apple-touch-icon.png      # iOS home-screen icon (180px)
│   ├── favicon-32x32.png         # Browser favicon (32px)
│   ├── favicon.ico               # Browser favicon (16/32/48px)
│   ├── index.html                # Self-contained GitHub Pages tactical console & dossier
│   ├── peregrin-logo.png         # Project logo (dashboard)
│   └── peregrin-mark.png         # Header mark for the site brand lockup
├── models/
│   ├── peregrin_v0.1-alpha.pt    # Baseline 640px weights (0.830 mAP50)
│   ├── peregrin_v0.2-alpha.pt    # 960px weights (0.851 mAP50, 0.705 drone recall)
│   └── peregrin_v0.3-alpha.pt    # Current 960px DUT-hardened weights (0.766 drone mAP50, 0.723 drone recall)
├── scripts/
│   ├── ingest_dut_anti_uav.py    # DUT Anti-UAV dataset ingestion and YOLO normalization
│   ├── prepare_dataset.py        # Base dataset unification and label normalization
│   └── train.py                  # YOLO training entrypoint
├── src/
│   └── detector.py               # Core inference, ByteTrack tracking, and HUD renderer
├── tests/
│   └── test_pipeline.py          # Automated pytest artifact, inference, and UI tests
├── CHANGELOG.md
├── LICENSE
├── README.md
├── requirements.txt
└── requirements-ui.txt
```

---

## Quickstart

### 1. Environment Setup

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-ui.txt
```

**Windows (Command Prompt):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
pip install -r requirements-ui.txt
```

### 2. Run Automated Tests

```bash
pytest -v
```

### 3. Launch Tactical Console

```bash
streamlit run dashboard/app.py
```

---

## Development Roadmap

- **`v0.1.0-alpha` (Completed):** Unified 5-class aerial baseline dataset (35,363 pairs), initial `yolo26n` training (`0.830 mAP50`), `src/detector.py` tracking/HUD engine, Streamlit console, and `pytest` suite.
- **`v0.2.0-alpha` (Completed):** Integrated 10,000 DUT Anti-UAV samples, scaled input resolution to `960x960` (`0.851 mAP50`, `0.763` drone `mAP50`, `0.705` drone recall), and deployed self-contained GitHub Pages C2 demo (`docs/index.html`).
- **`v0.3.0-alpha` (Completed):** DUT-hardened `960px` fine-tune (`models/peregrin_v0.3-alpha.pt`) lifting drone recall to `0.723` and drone `mAP50-95` to `0.505`, with all three checkpoints re-measured on one split. Documented cost: overall `mAP50` `0.834`, bird recall `0.563`.
- **`v0.4.0-alpha` (Planned):** Recover bird and missile recall (hard-negative mining, class-balanced sampling) while holding drone recall at or above `0.72`; add synthetic multi-angle renders, cluttered-background suppression, and a GPU latency benchmark.
