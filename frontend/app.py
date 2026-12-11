"""
ChessVision AI - Streamlit frontend.

Run from the project root:
    streamlit run frontend/app.py

The frontend only talks to the FastAPI backend over HTTP (CHESSVISION_BACKEND_URL,
default http://127.0.0.1:8000). It never loads a model itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="ChessVision AI", page_icon="♞", layout="wide", initial_sidebar_state="expanded")

from frontend.components import api, ui  # noqa: E402
from frontend.views import about, analysis, home, move_detection, performance  # noqa: E402

ui.inject_css()

with st.sidebar:
    st.markdown('<div class="cv-brand"><div class="logo">♞</div><div><div class="name">ChessVision AI</div>'
                '<div class="tag">From real-world chessboards to intelligent move analysis</div></div></div>',
                unsafe_allow_html=True)

PAGES = {
    "home": st.Page(home.render, title="Home", icon="🏠", default=True),
    "analysis": st.Page(analysis.render, title="Chessboard Analysis", icon="♟️", url_path="analysis"),
    "move": st.Page(move_detection.render, title="Move Detection", icon="🔁", url_path="move-detection"),
    "performance": st.Page(performance.render, title="Model Performance", icon="📊", url_path="performance"),
    "about": st.Page(about.render, title="About the Project", icon="📘", url_path="about"),
}
st.session_state["_pages"] = PAGES

nav = st.navigation(list(PAGES.values()), position="sidebar")
ui.sidebar_status(api.health())
with st.sidebar:
    st.caption(f"Backend: `{api.BACKEND_URL}`")
nav.run()
