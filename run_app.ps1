param()

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python is not available on PATH. Install Python 3.12 and re-run."
    exit 1
}

if (-not (Test-Path .venv)) {
    py -3.12 -m venv .venv -ErrorAction SilentlyContinue || python -m venv .venv
}

.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
