from __future__ import annotations

import streamlit as st

from frontend.components import api, ui


def render():
    st.markdown("# About the Project")
    st.markdown('<div class="cv-note">A university Computer Vision project: from a photo of a real chessboard to a '
                'legal chess position and move analysis.</div>', unsafe_allow_html=True)

    ui.card("Objectives", "<ul><li>Recognise a physical chess position from a single photograph.</li>"
                          "<li>Convert it into a validated FEN string that chess software understands.</li>"
                          "<li>Predict the moves a human would most likely play with our own neural network, and compare "
                          "them with the engine-best moves from Stockfish.</li>"
                          "<li>Detect the move played between two consecutive photos.</li></ul>")
    c1, c2 = st.columns(2)
    with c1:
        ui.card("Datasets", "<p><b>ChessReD / ChessReD2K</b> (Masouris &amp; van Gemert, 2023), Kaggle copy "
                            "<code>franciscoana/chessboard-corner-detect</code>: 2,078 photos from 20 games with piece "
                            "boxes and board corners. Official split by game: 1,442 train / 330 val / 306 test "
                            "(test games 0, 33, 76).</p><p><b>Lichess games</b> (<code>datasnaek/chess</code>, "
                            "games.csv): 19,113 games, 1.04M training and 115k test positions for the move model, also "
                            "split by game.</p>")
        ui.card("Computer vision pipeline",
                "<ol><li><b>Corner detector</b>: YOLO11s with 4 classes (a8, h8, h1, a1), one small box per board "
                "corner. The corners are semantic, so the board orientation follows from the class names. If one "
                "corner is hidden it is completed as a parallelogram.</li>"
                "<li><b>Piece detector</b>: YOLO11s with 12 classes (6 types × 2 colours), confidence ≥ 0.35.</li>"
                "<li><b>Perspective transformation</b>: <code>cv2.getPerspectiveTransform</code> maps the four "
                "corners to an 8×8 square; <code>warpPerspective</code> produces the top-down view.</li>"
                "<li><b>Square mapping</b>: the base of each piece (bottom-centre of the box, raised by "
                "BASE_FRAC = 0.05 of its height) is projected through the homography; the square it falls in gets "
                "the piece. When two detections share a square the more confident one wins.</li></ol>")
        ui.card("YOLO models", "<p>Both detectors were fine-tuned from YOLO11s at 1024 px on a T4 GPU. Horizontal "
                               "flips were disabled for the corner model, because a mirrored board is not a real "
                               "board and would swap corner identities.</p>")
    with c2:
        ui.card("FEN representation", "<p>Forsyth–Edwards Notation describes a position in one line: piece "
                                      "placement rank 8 → 1, side to move, castling rights, en passant square and "
                                      "two move counters. Only the placement is visible in a photo; the side to move "
                                      "is chosen by the user and the rest uses documented defaults. python-chess "
                                      "checks that the result is a legal position.</p>")
        ui.card("CNN move prediction", "<p>Input: 18 planes of 8×8 (12 piece planes, side to move, 4 castling "
                                       "rights, en passant). Network: a 3×3 conv stem with 64 channels, 6 residual "
                                       "blocks, a 1×1 conv to 32 channels and a linear layer to 4,096 outputs "
                                       "(from-square × 64 + to-square). Illegal moves are masked before the softmax, "
                                       "so every suggestion is legal. Trained for 8 epochs; top-1 34.77%, top-3 "
                                       "60.34% on held-out games versus 21.07% / 39.93% for the MLP baseline.</p>")
        ui.card("Stockfish integration", "<p>Stockfish is an open-source engine, not part of what was trained here. "
                                         "It is called through python-chess with multipv = 3 and 0.3 s per position. "
                                         "Scores are from White's point of view.</p>")
        ui.card("Technologies", "<p>Python · PyTorch · Ultralytics YOLO11 · OpenCV · python-chess · Stockfish · "
                                "FastAPI · Pydantic · Streamlit · Altair · pandas</p>")
    ui.card("Known limitations",
            "<ul><li>All models were trained on one board and piece set (ChessReD). Other sets, boards, lighting or "
            "steep camera angles may reduce accuracy; real-world accuracy was not measured.</li>"
            "<li>The side to move, castling rights and en passant cannot be read from a photo.</li>"
            "<li>Heavily occluded pieces (hands, tall pieces hiding short ones) may be missed.</li>"
            "<li>The whole board including its outer border must be visible; with 2 or more corners hidden, no board "
            "is found.</li>"
            "<li>The CNN predicts likely human moves, which are not always good moves.</li>"
            "<li>Move detection assumes exactly one move between the two photos.</li></ul>")
    try:
        s = api.models_status()
        with st.expander("Live model status (from the backend)"):
            for mdl in s["models"]:
                st.markdown(f"{ui.badge('loaded', 'ok') if mdl['loaded'] else ui.badge('missing', 'bad')} "
                            f"**{mdl['name']}** — `{mdl['path']}`" + (f"  \n{mdl['error']}" if mdl.get("error") else ""),
                            unsafe_allow_html=True)
            st.json({"device": s["device"], "torch": s["torch_version"], "ultralytics": s["ultralytics_version"],
                     "python-chess": s["python_chess_version"], "settings": s["inference_settings"]})
    except api.BackendError:
        pass
