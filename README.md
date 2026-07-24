# NeuroSpeak AI

A professional Streamlit application for personalized inner-speech EEG classification.

## Overview

NeuroSpeak AI is designed to decode raw imagined-speech EEG into four directional commands:
- Up
- Down
- Left
- Right

The application supports both:
- notebook result parsing for evaluation summaries
- single-trial prediction using a trained model and raw EEG epoch data

## Features

- Streamlit UI for model + EEG upload
- Subject-aware validation between `.joblib`, `-epo.fif`, and `_events.dat`
- EEG preprocessing, feature extraction, and prediction pipeline in `feature_pipeline.py`
- Increased Streamlit upload limit for large epoch files via `.streamlit/config.toml`
- Demo model and helper scripts included for repository validation

## Quick Start

### Windows (PowerShell)

```powershell
cd C:\Users\Soma\Downloads\NeuroSpeakAI_Professional_App_Repository
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Fallback when `py` is not available

```powershell
cd C:\Users\Soma\Downloads\NeuroSpeakAI_Professional_App_Repository
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Repository Structure

- `app.py` — main Streamlit application UI
- `feature_pipeline.py` — EEG preprocessing, feature extraction, and model prediction
- `.streamlit/config.toml` — Streamlit upload and message size limits
- `models/` — demo joblib model
- `sample_data/` — placeholder data references and dataset notes
- `scripts/` — helper scripts for validation and repository preparation
- `tests/` — basic smoke test coverage

## Recommended Workflow

1. Upload a completed evaluation notebook to inspect per-subject metrics.
2. Upload a trained `.joblib` model.
3. Upload a matching `-epo.fif` epochs file.
4. Upload the corresponding `_events.dat` file.
5. Select a single epoch and run the prediction pipeline.

## Notes

- The repository intentionally excludes full raw EEG recordings to keep the GitHub copy lightweight.
- Add any large `.fif` files to `.gitignore` and store them locally if required.
- The app is designed for multi-subject compatibility and can validate subject-specific uploads.

## Requirements

- Python 3.12
- See `requirements.txt` for all required packages

## License

This project is released under the MIT License. See `LICENSE` for details.
