# Changelog

All notable changes to **PEREGRIN** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0-alpha] - 2026-12-31

### Added
- **DUT-Hardened Release Checkpoint (`models/peregrin_v0.3-alpha.pt`):** 25-epoch fine-tune of `v0.2.0-alpha` at `960x960` (`batch=2`, cosine LR; run directory `runs/detect/peregrin_v03_dut`). Re-validated on the same 9,248-image / 14,527-instance split as `v0.1` and `v0.2`: **drone recall `0.723`** (was `0.705`), **drone `mAP50` `0.766`**, **drone `mAP50-95` `0.505`** (was `0.497`).
- **Cross-Checkpoint Validation Tables:** Per-class metrics for all three checkpoints on one split, published in `README.md` and `docs/index.html`.

### Changed
- **Project Rebrand (`aegisCUAS` → `PEREGRIN`):** Renamed the detector class to `PeregrinDetector`, renamed the release checkpoints to `models/peregrin_v0.1-alpha.pt`, `models/peregrin_v0.2-alpha.pt` and `models/peregrin_v0.3-alpha.pt`, and pointed training output at `runs/detect/peregrin_runs`.
- **Detector Hardening (`src/detector.py`):** Added project-root config path resolution, a `weights_path` override for checkpoint switching, and automatic CPU fallback when the configured CUDA device cannot be initialised.
- **Repository Cleanup:** Removed unused empty module stubs, archived/duplicate training runs, duplicate dataset copies and stale `aegisCUAS` checkpoint aliases; the dashboard now defaults to the checkpoint configured in `configs/default.yaml`.
- **Default Weights (`configs/default.yaml`, `dashboard/app.py`):** `models/peregrin_v0.3-alpha.pt` now loads by default; `v0.2.0-alpha` and `v0.1.0-alpha` stay selectable in the console and on the site.
- **Documentation & Site (`README.md`, `docs/index.html`, `CHANGELOG.md`):** Console readouts, validation tables and the checkpoint selector updated to the measured `v0.3.0-alpha` figures, including the CPU latency measurement (`93.1 ms` per `960px` frame) used because the CUDA driver was unavailable on the release host.

### Fixed
- **Console Checkpoint Selector (`dashboard/app.py`):** The sidebar weights dropdown now lists bare checkpoint file names (`peregrin_v0.3-alpha.pt`, `peregrin_v0.2-alpha.pt`, `peregrin_v0.1-alpha.pt`) instead of absolute host paths, so the console no longer exposes the operator's local directory layout. Selection still resolves to the full path internally, and the console stops with a clear message when `models/` contains no checkpoints.

### Known Trade-off
- **Overall `mAP50` regressed (`0.851` → `0.834`):** Bird recall fell `0.644` → `0.563` and missile recall `0.807` → `0.747` in exchange for the drone-class gains above. `v0.2.0-alpha` remains shipped as the higher-overall-`mAP` alternative.

## [0.2.0-alpha] - 2026-12-04

### Added
- **DUT Anti-UAV Dataset Ingestion (`scripts/ingest_dut_anti_uav.py`):** Normalized and merged 10,000 long-range and small-target UAV frames (`5,200` train, `2,600` val, `2,200` test; `10,108` bounding boxes) into `datasets/aerial/unified/`, bringing total dataset scale to 51,032 image/label pairs.
- **High-Resolution Release Checkpoint (`models/peregrin_v0.2-alpha.pt`):** Fine-tuned `yolo26n` at `960x960` resolution (`AdamW`, `lr0=0.0005`, `AMP` enabled) across 43,163 train/val images, achieving `0.851` overall `mAP50` (`0.880` precision, `0.804` recall) and `0.763` drone `mAP50` (`0.705` drone recall) at `4.2 ms` inference latency.
- **Interactive GitHub Pages Tactical Demo (`docs/index.html`):** Built a zero-dependency MIL-STD C2 console and engineering dossier featuring a live EO/IR sensor simulation, `v0.1.0-alpha` vs `v0.2.0-alpha` sensitivity comparison, and empirical validation benchmarks.

### Changed
- **Default Inference Resolution (`configs/default.yaml`):** Updated active weights to `models/peregrin_v0.2-alpha.pt` and increased default inference resolution from `640` to `960` pixels to preserve micro-UAV silhouette fidelity.
- **Documentation & Quickstart (`README.md`):** Added cross-platform Linux/Windows installation commands, `v0.2.0-alpha` benchmark comparisons, and GitHub Pages showcase links.

## [0.1.0-alpha] - 2026-11-20

### Added
- **Unified Aerial Dataset (`datasets/aerial/unified/`):** Integrated and validated 35,363 image/label pairs (28,715 train, 6,648 validation) across 5 standardized classes (`drone`, `bird`, `airplane`, `helicopter`, `missile`).
- **Baseline Detection Model (`models/peregrin_v0.1-alpha.pt`):** Trained `yolo26n` for 30 epochs at `640x640` resolution, achieving `0.830 mAP50` (`0.868` precision, `0.781` recall) at `2.4 ms` per-frame inference speed.
- **Core Inference & Tracking Engine (`src/detector.py`):** Implemented `PeregrinDetector` with ByteTrack target ID persistence, automated threat-level classification (`CRITICAL` to `IGNORE`), and real-time OpenCV HUD overlay.
- **Offline Tactical Console (`dashboard/app.py`):** Built a local Streamlit dashboard supporting Image Upload, Video File playback, Live Webcam feeds, dynamic confidence thresholding, and model checkpoint switching.
- **Automated Verification Suite (`tests/test_pipeline.py`):** Added `pytest` checks validating release artifacts, YAML class schemas, synthetic frame inference, and headless Streamlit UI rendering.