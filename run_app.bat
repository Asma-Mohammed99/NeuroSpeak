@echo off
where python >nul 2>&1
if errorlevel 1 (
  echo Python is not on PATH. Install Python 3.12 and re-run.
  exit /b 1
)
IF NOT EXIST .venv (
  py -3.12 -m venv .venv || python -m venv .venv
)
.\.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
