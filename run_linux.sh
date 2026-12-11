#!/usr/bin/env bash
# ChessVision AI - start backend (FastAPI) and frontend (Streamlit) on Linux/macOS.
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
BACK=$!
trap 'kill $BACK 2>/dev/null' EXIT INT TERM
echo "[ChessVision AI] waiting for the backend ..."
for i in $(seq 1 90); do
  if curl -fs http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
  sleep 1
done
python -m streamlit run frontend/app.py --server.port 8501
