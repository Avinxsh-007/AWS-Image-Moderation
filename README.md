# Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition

### Local AI Prototype — AWS Integration in Progress

> **Release Scope (Local-Only Prototype — Ready for GitHub):**
> - **Active Today (100% Local):** Runs [`Falconsai/nsfw_image_detection`](https://huggingface.co/Falconsai/nsfw_image_detection) locally via Python, PyTorch, and Hugging Face Transformers with a dark Cyber-SOC **Streamlit** dashboard, **Plotly** analytics, and local **SQLite** history.
> - **Zero Cloud Requirements:** Works offline after first-run model download. Requires **no AWS account, no AWS credentials, and no `boto3` installation** to run locally.
> - **Future AWS Integration (Planned / Not Active):** Reference AWS modules, templates, and mocked unit tests (`aws/`, `aws_lambda/`, `database/athena_store.py`, `services/aws_moderation_service.py`) are preserved in the repository for a future cloud phase and are **disabled** in this release.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [Screenshots (Placeholders)](#3-screenshots-placeholders)
4. [Architecture of the Current Local Prototype](#4-architecture-of-the-current-local-prototype)
5. [Technology Stack](#5-technology-stack)
6. [Project Folder Structure](#6-project-folder-structure)
7. [Windows Installation & Virtual Environment Setup](#7-windows-installation--virtual-environment-setup)
8. [Dependency Installation (`requirements.txt` vs. Optional AWS Dev)](#8-dependency-installation-requirementstxt-vs-optional-aws-dev)
9. [Model Download & First-Run Behaviour](#9-model-download--first-run-behaviour)
10. [Launching the Streamlit Application](#10-launching-the-streamlit-application)
11. [Running Tests](#11-running-tests)
12. [Decision Logic (`SAFE`, `FLAGGED`, `REVIEW`)](#12-decision-logic-safe-flagged-review)
13. [Known Limitations](#13-known-limitations)
14. [Security & Privacy Notes](#14-security--privacy-notes)
15. [Future AWS Integration Roadmap](#15-future-aws-integration-roadmap)

---

## 1. Project Overview

This project is the standalone, local testing and learning prototype for an automated AI image moderation platform (**Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition**). It lets you upload images through a modern **Cyber-SOC Streamlit** interface, validate and preprocess them locally, run real pretrained Vision Transformer (`ViTForImageClassification`) inference on your Windows laptop, apply configurable confidence thresholds (`SAFE` / `FLAGGED` / `REVIEW`), persist records in SQLite, and inspect interactive Plotly analytics—without deploying cloud infrastructure or incurring cloud costs.

---

## 2. Key Features

- **Real Local AI Classification:** Uses `Falconsai/nsfw_image_detection` (`normal` vs. `nsfw`) with Softmax confidence scores—no mock classifiers or rule-based substitutes.
- **Automatic First-Run Weight Download:** Downloads `config.json`, `preprocessor_config.json`, and `model.safetensors` (~343 MB) automatically on first use into `local_models/`, then runs offline via `local_files_only=True`.
- **CPU & Optional GPU Inference:** Runs out-of-the-box on laptop CPUs; automatically utilizes CUDA GPU if available (with automatic CPU fallback).
- **Robust Image Validation & Guardrails:** Supports `.jpg`, `.jpeg`, `.png`, and `.webp` using **Pillow** (header check, EXIF orientation, RGBA-to-RGB compositing) and **OpenCV** (`cv2.imdecode`), plus custom errors for unsupported formats, corrupted images, missing models, and low Windows RAM.
- **Cyber-SOC Dashboard & Horizontal Navbar:** Dark navy/cyan UI featuring a compact telemetry header, clean text-based horizontal website navigation across all 7 sections, KPI cards, and 5 dark-theme Plotly charts.
- **Configurable Policy Engine:** Routes uncertain or borderline predictions into `REVIEW` using adjustable thresholds in **Settings**.
- **Persistent SQLite History:** Stores moderation logs in `data/moderation_history.db` and test copies in `test_data/`, with search, filtering, and confirmation-protected cleanup (original user files outside `test_data/` are never touched).

---

## 3. Screenshots (Placeholders)

> Screenshots are not yet captured in this repository. Before final project submission, save PNG captures of your running dashboard under `docs/screenshots/` using the filenames below:

| Dashboard Section | Placeholder Path | What to Capture |
| :--- | :--- | :--- |
| **Dashboard Overview** | `docs/screenshots/01_dashboard_overview.png` | Compact Cyber-SOC header, horizontal navbar, 4 KPI cards, timeline/donut charts, and recent SQLite table |
| **Image Upload** | `docs/screenshots/02_image_upload.png` | File uploader, image preview card, dimensions, and `Analyze Image Locally` action |
| **Moderation Results** | `docs/screenshots/03_moderation_results.png` | Verdict card with `SAFE`/`FLAGGED`/`REVIEW` badge, predicted class (`normal`/`nsfw`), confidence %, and probability bar chart |
| **Moderation History** | `docs/screenshots/04_moderation_history.png` | Searchable & filterable SQLite ledger and confirmation-gated clear panel |
| **Analytics** | `docs/screenshots/05_analytics.png` | 2×2 Plotly analytics grid (decisions, categories, confidence histogram, activity timeline) |
| **Settings** | `docs/screenshots/06_settings.png` | Threshold sliders (`safe_threshold`, `flag_threshold`, margin, floor) and Local Environment Status panel |
| **About** | `docs/screenshots/07_about.png` | Local architecture pipeline, model scope/limitations, and privacy notes |

---

## 4. Architecture of the Current Local Prototype

```text
User Uploads Image (.jpg / .jpeg / .png / .webp)
        │
        ▼
Streamlit Cyber-SOC Frontend (app.py + frontend/pages.py)
        │
        ▼
Image Validation & RGB Conversion (utils/image_utils.py: Pillow + OpenCV)
        │
        ▼
Local AI Model (models/classifier.py: Falconsai/nsfw_image_detection on CPU / optional GPU)
        │
        ▼
Predicted Class (normal / nsfw) + Softmax Confidence Score
        │
        ▼
Moderation Decision Engine (services/decision_engine.py → SAFE / FLAGGED / REVIEW)
        │
        ├──► Save test copy in test_data/ (original file untouched)
        └──► Persist record in data/moderation_history.db (database/sqlite_store.py)
        │
        ▼
Dashboard Overview, Moderation History & Plotly Analytics
```

---

## 5. Technology Stack

| Layer | Technology (Active Local Release) | Purpose |
| :--- | :--- | :--- |
| **Language** | Python `3.12` (64-bit on Windows) | Core application runtime |
| **Frontend** | Streamlit (`>=1.38.0`) | Cyber-SOC dashboard, top navigation, uploader, settings |
| **AI & Deep Learning** | PyTorch (`>=2.4.0`), Hugging Face `transformers` (`>=4.51.0`), `safetensors` (`>=0.4.3`) | Loads & runs `Falconsai/nsfw_image_detection` locally |
| **Image Processing** | Pillow (`>=10.3.0`), OpenCV (`>=4.9.0`) | Validation, EXIF transpose, RGBA→RGB conversion |
| **Data & Analytics** | Pandas (`>=2.2.0`), Plotly (`>=5.22.0`) | History ledger and interactive charts |
| **Local Persistence** | Python `sqlite3` (stdlib) | Local database (`data/moderation_history.db`) |
| **Testing** | `pytest` (`>=8.0.0`), Streamlit `AppTest` | Automated unit, inference, persistence, and UI tests |
| **Optional AWS Dev** *(inactive)* | `boto3` (`>=1.35.0` in `requirements-aws-dev.txt`) | Needed only if running mocked AWS unit tests |

---

## 6. Project Folder Structure

```text
AWS Project/
├── .streamlit/
│   └── config.toml                    # Dark Cyber-SOC Streamlit theme
├── data/
│   └── .gitkeep                       # Holds local SQLite DB (moderation_history.db, gitignored)
├── database/
│   ├── __init__.py
│   ├── sqlite_store.py                # Active local SQLite HistoryStoreProtocol implementation
│   ├── athena_store.py                # [Future AWS] Planned Athena store (unused locally)
│   └── cached_store.py                # [Future AWS] Short-TTL cache wrapper (unused locally)
├── frontend/
│   ├── __init__.py
│   ├── charts.py                      # Dark Cyber-SOC Plotly charts
│   ├── pages.py                       # Renderers for all 7 dashboard pages
│   └── styles.py                      # Compact header, horizontal text navbar & cards
├── local_models/
│   └── .gitkeep                       # Auto-downloaded Falconsai weights live here (gitignored)
├── models/
│   ├── __init__.py
│   ├── classifier.py                  # ViT preprocessing, CPU/GPU inference & CLI
│   └── model_loader.py                # Auto-download on first use + local_files_only=True loader
├── services/
│   ├── __init__.py
│   ├── backend_factory.py             # Enforces Local Mode (AWS disabled in this release)
│   ├── decision_engine.py             # SAFE / FLAGGED / REVIEW threshold logic
│   ├── interfaces.py                  # HistoryStoreProtocol & ModerationServiceProtocol
│   ├── moderation_service.py          # Active local orchestration & test_data/ helper
│   └── aws_moderation_service.py      # [Future AWS] Planned S3+Lambda service (unused locally)
├── test_data/
│   ├── .gitkeep
│   └── sample_safe_test.png           # Harmless synthetic test image (uploaded copies are gitignored)
├── tests/                             # Automated pytest suite
├── utils/
│   ├── __init__.py
│   ├── config.py                      # Model ID, paths, formats & default thresholds
│   ├── exceptions.py                  # Custom user-friendly exception classes
│   ├── image_utils.py                 # Pillow + OpenCV validation & RGB preprocessing
│   ├── memory_utils.py                # Windows RAM/commit guardrails
│   └── aws_config.py                  # [Future AWS] Env-var config (lazy boto3 import; unused locally)
├── aws/                               # [Future AWS] Undeployed S3, IAM & Athena templates
├── aws_lambda/                        # [Future AWS] Standalone Lambda handler (undeployed)
├── scripts/
│   └── package_lambda.py              # [Future AWS] Offline Lambda zip builder
├── .env.example                       # Non-secret configuration template (placeholders only)
├── .gitignore                         # Excludes .venv/, weights, DBs, uploads, secrets & caches
├── app.py                             # Streamlit entry point (run from project root)
├── README.md
├── requirements.txt                   # Local runtime & testing dependencies (no boto3 required)
└── requirements-aws-dev.txt           # Optional dependencies for running mocked AWS tests
```

---

## 7. Windows Installation & Virtual Environment Setup

### Prerequisites
- **OS:** Windows 10 or Windows 11 (64-bit)
- **Python:** Python `3.12` (64-bit) with `pip` — verify with `python --version`
- **Hardware:** 8 GB RAM recommended (~1.5–2 GB used while the ViT model is loaded), ~2.5 GB free disk space, standard multi-core CPU (CUDA GPU optional)
- **Internet:** Required once for package installation and first-run model download

Open **Windows PowerShell** inside the project root directory:

```powershell
cd "<path-to-project>\AWS Project"

# Create and activate an isolated virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> **If PowerShell blocks script activation:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then re-run `.\.venv\Scripts\Activate.ps1`.

---

## 8. Dependency Installation (`requirements.txt` vs. Optional AWS Dev)

### A. Local Application Install (Recommended — No AWS SDK Required)
Install CPU-only PyTorch first (saves ~2 GB disk space on laptops without a CUDA GPU), then install `requirements.txt`:

```powershell
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip check
```

*(Optional GPU users: install the CUDA-enabled PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.)*

### B. Optional AWS Dev/Test Install (Only for Mocked AWS Tests)
If you also want to run the optional mocked AWS adapter and Lambda unit tests (`boto3` / `botocore`), install:

```powershell
pip install -r requirements-aws-dev.txt
```

---

## 9. Model Download & First-Run Behaviour

- **Model:** [`Falconsai/nsfw_image_detection`](https://huggingface.co/Falconsai/nsfw_image_detection) (`ViTForImageClassification`, `224 × 224` input, ~343 MB `model.safetensors`, Apache-2.0)
- **First Run:** The first time you analyze an image in Streamlit (or run the CLI below), `models/model_loader.py` automatically downloads `config.json`, `preprocessor_config.json`, and `model.safetensors` from Hugging Face into `local_models/Falconsai--nsfw_image_detection/`.
- **Subsequent Runs:** All loads use `local_files_only=True`—no internet connection is needed afterward.
- **GitHub Safety:** `local_models/*` (except `.gitkeep`) is ignored in `.gitignore` so model weights are never pushed to GitHub.

### Optional CLI Check
```powershell
.\.venv\Scripts\Activate.ps1
python -m models.classifier test_data\sample_safe_test.png
python -m models.classifier test_data\sample_safe_test.png --offline-only
```

---

## 10. Launching the Streamlit Application

Always run from the project root directory with `.venv` activated (no AWS credentials required):

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

To enforce strict offline Hugging Face mode after initial download:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
streamlit run app.py
```

---

## 11. Running Tests

With `.venv` activated from the project root:

```powershell
pytest -v
```

- **Local-only install (`requirements.txt`):** All core local tests (image validation, real `Falconsai` inference, decision logic, SQLite persistence, and 7-page Streamlit dashboard) execute normally; optional AWS tests that require `boto3`/`botocore` skip cleanly via `pytest.importorskip`.
- **Full dev install (`requirements-aws-dev.txt`):** All local **and** mocked AWS unit tests execute without making any live AWS calls.

---

## 12. Decision Logic (`SAFE`, `FLAGGED`, `REVIEW`)

`services/decision_engine.py` evaluates `Falconsai/nsfw_image_detection` Softmax scores (`normal`, `nsfw`) using configurable thresholds:

| Threshold | Default | Behavior |
| :--- | :---: | :--- |
| `safe_threshold` | `0.70` | Minimum `normal` confidence required for **`SAFE`** |
| `flag_threshold` | `0.60` | Minimum `nsfw` confidence required for **`FLAGGED`** |
| `review_margin_threshold` | `0.15` | Minimum gap between top two classes; closer predictions route to **`REVIEW`** |
| `unsafe_review_floor` | `0.25` | Caution guardrail: if `nsfw >= 0.25`, even a `normal` winner routes to **`REVIEW`** |

---

## 13. Known Limitations

- **Binary Category Scope:** `Falconsai/nsfw_image_detection` detects only `normal` vs. `nsfw` (adult/explicit imagery). It does **not** detect violence, gore, weapons, hate symbols, drugs, or offensive text.
- **Probabilistic Predictions:** Confidence scores are not guaranteed proof; borderline or edge-case images (e.g., swimwear, art, medical photos) may require human review (`REVIEW`).
- **Laptop Memory Footprint:** Loading PyTorch + ViT weights + Streamlit uses ~1.5–2 GB RAM; running multiple heavy ML processes concurrently on an 8 GB laptop can trigger the `InsufficientMemoryError` guardrail.

---

## 14. Security & Privacy Notes

- **Zero Cloud Uploads in Local Release:** Uploaded images are copied only into local `test_data/` and analyzed on your laptop; original files elsewhere on disk are never modified or deleted.
- **Zero Hardcoded Secrets:** No API keys, tokens, or AWS credentials exist in the codebase.
- **`.gitignore` Protections:** Excludes `.venv/`, `local_models/*`, `test_data/*`, `data/*.db*`, `.env`, `.env.*` (allowing `.env.example`), `*.key`, `*.pem`, `.streamlit/secrets.toml`, `*.log`, `*.tmp`, `dist/`, and Python caches.
- **Safe Database Cleanup:** Clearing history from **Moderation History** requires explicit checkbox confirmation.

---

## 15. Future AWS Integration Roadmap

> **Status: Planned Only — Not Active or Deployed.** All AWS code and templates listed below are offline reference artifacts kept behind `HistoryStoreProtocol` and `ModerationServiceProtocol` for a future Cloud Computing phase:

1. **Amazon S3 (`aws/s3_bucket_config.json`):** Private, SSE-S3 encrypted bucket with `uploads/` (images), `results/` (Lambda JSON verdicts), and `athena-results/` (14-day lifecycle expiry).
2. **AWS Lambda (`aws_lambda/handler.py`):** Event-driven Python 3.12 handler triggered **only** by `s3:ObjectCreated:*` on `uploads/` (preventing recursive loops), with idempotency checks and exponential backoff retries.
3. **Amazon Rekognition (`aws_lambda/rekognition_policy.py`):** Planned cloud replacement for the local ViT model via `DetectModerationLabels` (expanding detection to Violence, Visually Disturbing, Drugs, Hate Symbols, etc.).
4. **AWS IAM (`aws/iam_*.json`):** Least-privilege execution role for Lambda and scoped permissions for the dashboard.
5. **AWS Glue & Amazon Athena (`aws/athena_setup.sql`, `database/athena_store.py`):** Serverless SQL queries over S3 `results/` JSON using parameterized `ExecutionParameters` and configurable query output locations.
