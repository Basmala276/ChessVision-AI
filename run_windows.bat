@echo off
REM ChessVision AI - start backend (FastAPI) and frontend (Streamlit) on Windows.
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo [ChessVision AI] Virtual environment not found. Create it first:
    echo     py -3.11 -m venv .venv
    echo     .venv\Scripts\activate
    echo     pip install -r requirements.txt
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo [ChessVision AI] Starting backend on http://127.0.0.1:8000 ...
start "ChessVision AI - backend" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
echo [ChessVision AI] Waiting for the models to load ...
:wait
timeout /t 2 /nobreak >nul
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health -TimeoutSec 2) | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 goto wait
echo [ChessVision AI] Starting frontend on http://localhost:8501 ...
start "ChessVision AI - frontend" cmd /k ".venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501"
echo [ChessVision AI] Both services started. Close their windows to stop them.
