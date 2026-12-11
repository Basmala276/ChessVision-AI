"""HTTP client for the FastAPI backend. The frontend never loads a model itself."""
from __future__ import annotations

import os

import requests
import streamlit as st

BACKEND_URL = os.environ.get("CHESSVISION_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.environ.get("CHESSVISION_FRONTEND_TIMEOUT", "180"))


class BackendError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _handle(r: requests.Response):
    if r.ok:
        return r.json()
    try:
        detail = r.json().get("detail", r.text)
    except Exception:
        detail = r.text
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(f"{'.'.join(str(x) for x in d.get('loc', []))}: {d.get('msg')}" for d in detail)
    raise BackendError(str(detail), r.status_code)


def _req(method: str, path: str, **kw):
    try:
        r = requests.request(method, BACKEND_URL + path, timeout=kw.pop("timeout", TIMEOUT), **kw)
    except requests.ConnectionError:
        raise BackendError(f"Cannot reach the backend at {BACKEND_URL}. Start it with: "
                           "uvicorn backend.main:app --host 127.0.0.1 --port 8000")
    except requests.Timeout:
        raise BackendError("The backend did not answer in time.")
    return _handle(r)


@st.cache_data(ttl=10, show_spinner=False)
def health() -> dict | None:
    try:
        return _req("GET", "/health", timeout=4)
    except BackendError:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def models_status() -> dict:
    return _req("GET", "/models/status", timeout=8)


@st.cache_data(ttl=300, show_spinner=False)
def metrics() -> dict:
    return _req("GET", "/metrics", timeout=10)


@st.cache_data(ttl=60, show_spinner=False)
def samples() -> dict:
    return _req("GET", "/samples", timeout=10)


@st.cache_data(ttl=600, show_spinner=False, max_entries=64)
def sample_bytes(sample_id: str) -> bytes:
    try:
        r = requests.get(f"{BACKEND_URL}/samples/{sample_id}", timeout=30)
    except requests.ConnectionError:
        raise BackendError(f"Cannot reach the backend at {BACKEND_URL}.")
    if not r.ok:
        raise BackendError(f"Sample {sample_id} not available ({r.status_code})", r.status_code)
    return r.content


def analyze(image: bytes, filename: str, side: str, **opts) -> dict:
    data = {"side_to_move": side}
    data.update({k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in opts.items() if v is not None})
    return _req("POST", "/analyze", files={"file": (filename, image)}, data=data)


def moves(fen: str, stockfish_time: float | None = None) -> dict:
    body = {"fen": fen}
    if stockfish_time:
        body["stockfish_time"] = stockfish_time
    return _req("POST", "/moves", json=body)


def detect_move(before: bytes, before_name: str, after: bytes, after_name: str, turn: str = "auto") -> dict:
    return _req("POST", "/detect-move", files={"before": (before_name, before), "after": (after_name, after)},
                data={"turn": turn})
