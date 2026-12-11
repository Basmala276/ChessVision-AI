from __future__ import annotations

import streamlit as st

from frontend.components import api, ui

FEATURES = [
    ("◎", "Board corner detection", "A YOLO11s detector finds the four outer corners and names them a1, a8, h1, h8, "
                                     "so orientation comes from the board itself."),
    ("♜", "Piece recognition", "A second YOLO11s model detects all 12 piece types with their colour and confidence."),
    ("⬚", "Perspective correction", "An OpenCV homography warps the photo into a square, top-down 8×8 board."),
    ("♙", "FEN reconstruction", "Each piece base is projected onto the board, giving an 8×8 matrix, a FEN string "
                                "and a python-chess legality check."),
    ("🧠", "Human move prediction", "A residual CNN trained on ~1M positions from real games predicts the three most "
                                   "likely human moves."),
    ("⚙", "Stockfish analysis", "The Stockfish engine recommends the three strongest moves with evaluations."),
]

PIPELINE = [
    ("1", "Photo", "upload a real board"), ("2", "Corners", "YOLO · a1 a8 h1 h8"), ("3", "Pieces", "YOLO · 12 classes"),
    ("4", "Homography", "OpenCV warp"), ("5", "Squares", "piece base → square"), ("6", "FEN", "python-chess check"),
    ("7", "Moves", "CNN + Stockfish"),
]


def _go_analysis(sample_id: str | None = None):
    if sample_id:
        st.session_state["preselect_sample"] = sample_id
    st.switch_page(st.session_state["_pages"]["analysis"])


def render():
    st.markdown(
        '<div class="cv-hero"><h1>ChessVision AI</h1>'
        '<div class="sub">From Real-World Chessboards to Intelligent Move Analysis.</div>'
        '<p>Upload a photograph of a physical chessboard. ChessVision AI finds the board, recognises every piece, '
        'rebuilds the position as a FEN string, and then shows the moves a human would most likely play next '
        '(a CNN trained for this project) next to the strongest moves found by the Stockfish engine.</p></div>',
        unsafe_allow_html=True)
    st.write("")
    c1, c2, _ = st.columns([1.1, 1.1, 3])
    if c1.button("♟  Start Analysis", type="primary", width="stretch"):
        _go_analysis()
    sample_list = []
    try:
        sample_list = api.samples().get("samples", [])
    except api.BackendError:
        pass
    if c2.button("🖼  Try a Sample Image", width="stretch", disabled=not sample_list,
                 help=None if sample_list else "No samples installed yet (run scripts/prepare_samples.py)"):
        _go_analysis(sample_list[0]["id"])

    ui.section("What it does")
    cols = st.columns(3)
    for k, (icon, title, text) in enumerate(FEATURES):
        with cols[k % 3]:
            st.markdown(f'<div class="cv-card cv-feature"><div class="icon">{icon}</div><h4>{ui.esc(title)}</h4>'
                        f'<p>{ui.esc(text)}</p></div>', unsafe_allow_html=True)

    ui.section("The pipeline")
    st.markdown('<div class="cv-flow">' + "".join(
        f'<div class="cv-step"><div class="n">STEP {n}</div><div class="t">{ui.esc(t)}</div><div class="d">{ui.esc(d)}</div></div>'
        for n, t, d in PIPELINE) + "</div>", unsafe_allow_html=True)

    ui.section("Example chessboards", "Real photographs from the held-out test games of the ChessReD2K dataset. "
                                      "Click one to analyse it.")
    if not sample_list:
        st.info("No sample photos installed yet. Run `python scripts/prepare_samples.py` once (needs a Kaggle "
                "account, see README) to copy a few held-out test images into `samples/dataset_test/`.")
        return
    cols = st.columns(4)
    for k, s in enumerate(sample_list[:8]):
        with cols[k % 4]:
            try:
                st.image(api.sample_bytes(s["id"]), width="stretch")
            except api.BackendError:
                continue
            st.caption(f"**{s['title']}** · {s.get('category') or ''}")
            if st.button("Analyze", key=f"home_s_{s['id']}", width="stretch"):
                _go_analysis(s["id"])
