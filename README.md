# NeuroSpeak AI 

NeuroSpeak AI is a Streamlit-based multi-subject EEG prediction interface. It demonstrates personalized inner-speech classification, decoding raw brain waves into four directional commands (Up, Down, Left, Right). 

The application utilizes a subject-wise personalized methodology, as brain wave patterns are highly unique to individuals.

## Included files

- `app.py` - Streamlit interface for multi-subject evaluation, trial selection, and brain wave visualization.
- `requirements.txt` - Python dependencies.
- `DATASET.md` - Instructions for handling the 0.9GB EEG `.fif` files.
- `.streamlit/config.toml` - Streamlit Cloud configuration to manage upload limits.
- `models/` - Directory for participant-specific `.joblib` models.
- `demo_files/` - Directory for truncated, cloud-friendly `.fif` and `.dat` samples.

## Requirements

- Python 3.9 or newer
- Internet access during initial dependency installation

## Run on Windows PowerShell

```powershell
Set-Location "path\to\NeuroSpeak"
py -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
