from __future__ import annotations

import json
import time

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from frontend.components.chess_widgets import EVAL_HELP, board_svg, cnn_move_cards, stockfish_move_cards

SIDE_LABEL = {"w": "White to move", "b": "Black to move"}


# --------------------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------------------
def _input_panel():
    st.markdown("# Chessboard Analysis")
    st.markdown('<div class="cv-note">Upload a photo of a physical board, choose who is to move, and run the full '
                'computer-vision and move-analysis pipeline.</div>', unsafe_allow_html=True)
    st.write("")
    samples = []
    try:
        samples = api.samples().get("samples", [])
    except api.BackendError:
        pass
    pre = st.session_state.pop("preselect_sample", None)
    tabs = ["📤 Upload a photo", "🖼 Sample gallery"]
    source_default = 1 if (pre and samples) else 0
    source = st.radio("Image source", tabs, index=source_default, horizontal=True, label_visibility="collapsed")

    image_bytes, name, sample = None, None, None
    left, right = st.columns([1.25, 1])
    with left:
        if source == tabs[0]:
            up = st.file_uploader("Drag and drop a chessboard photo", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                  help="JPEG/PNG/WEBP/BMP, up to 20 MB. The whole board, including its outer edge, "
                                       "should be visible.")
            if up is not None:
                image_bytes, name = up.getvalue(), up.name
        else:
            if not samples:
                st.info("No sample images installed. Run `python scripts/prepare_samples.py` (see README).")
            else:
                ids = [s["id"] for s in samples]
                idx = ids.index(pre) if pre in ids else 0
                labels = {s["id"]: f"{s['title']}  ·  {s.get('category') or ''}" for s in samples}
                sid = st.selectbox("Choose a sample", ids, index=idx, format_func=lambda i: labels[i])
                sample = next(s for s in samples if s["id"] == sid)
                try:
                    image_bytes, name = api.sample_bytes(sid), sample["file"]
                except api.BackendError as e:
                    st.error(str(e))
                st.caption(f"Source: {sample['source']}" + (f" · image id {sample['image_id']}" if sample.get("image_id") is not None else ""))
                if sample.get("ground_truth_fen"):
                    st.caption(f"Ground-truth FEN: `{sample['ground_truth_fen']}`")
    with right:
        if image_bytes:
            st.image(image_bytes, caption=name, width="stretch")
        else:
            st.markdown('<div class="cv-card" style="text-align:center;padding:3rem 1rem"><div style="font-size:3rem;'
                        'color:#d4af37">♞</div><p>Your image preview appears here.</p></div>', unsafe_allow_html=True)

    default_side = 0
    if sample and sample.get("side_to_move") == "b":
        default_side = 1
    c1, c2 = st.columns([1.3, 1])
    with c1:
        side = st.radio("Side to move", ["w", "b"], index=default_side, format_func=lambda s: SIDE_LABEL[s],
                        horizontal=True,
                        help="A photo cannot show whose turn it is, so please choose it.")
    with st.expander("⚙ Advanced settings (defaults = notebook settings)"):
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown("**FEN metadata**")
            cmode = st.selectbox("Castling rights", ["auto", "none", "custom"],
                                 help="auto = notebook rule: a right is granted only if king and rook stand on "
                                      "their original squares.")
            castling = "auto" if cmode == "auto" else "-" if cmode == "none" else st.text_input("Castling (e.g. KQkq)", "KQkq")
            ep = st.text_input("En passant square", "-", help="'-' or a square such as e3 / d6")
            hm = st.number_input("Halfmove clock", 0, 500, 0)
            fm = st.number_input("Fullmove number", 1, 500, 1)
        with a2:
            st.markdown("**Recognition**")
            piece_conf = st.slider("Piece confidence threshold", 0.05, 0.90, 0.35, 0.05,
                                   help="Notebook value: 0.35 (PIECE_CONF)")
            base_frac = st.slider("BASE_FRAC (piece base offset)", 0.0, 0.30, 0.05, 0.01,
                                  help="Notebook value: 0.05, tuned on the training split")
            orient = st.toggle("Orientation fix", value=False,
                               help="Notebook: off (it reduced validation accuracy from 99.91% to 96.01%)")
        with a3:
            st.markdown("**Engine & display**")
            sf_time = st.slider("Stockfish think time (s)", 0.1, 3.0, 0.3, 0.1, help="Notebook value: 0.3 s")
            labels = st.toggle("Show class + confidence on boxes", value=True)
    run = st.button("🔍 Analyze Chessboard", type="primary", disabled=image_bytes is None)
    if run and image_bytes:
        opts = dict(castling=castling, en_passant=ep, halfmove=int(hm), fullmove=int(fm), piece_conf=piece_conf,
                    base_frac=base_frac, use_orientation_fix=orient, stockfish_time=sf_time, show_box_labels=labels)
        _run(image_bytes, name, side, opts, sample)


def _run(image_bytes: bytes, name: str, side: str, opts: dict, sample: dict | None):
    with st.status("Analyzing chessboard…", expanded=True) as status:
        st.write("① Uploading image to the inference server")
        st.write("② Detecting board corners and chess pieces (YOLO) → homography → squares → FEN")
        st.write("③ Predicting human moves (CNN) and running Stockfish")
        t0 = time.time()
        try:
            res = api.analyze(image_bytes, name, side, **opts)
        except api.BackendError as e:
            status.update(label="Analysis failed", state="error", expanded=True)
            if e.status == 422:
                st.error(f"**Could not analyse this image.** {e}")
            else:
                st.error(str(e))
            return
        tm = res["timings_ms"]
        st.write(f"✓ Corners {tm.get('corner_detection_ms', 0):.0f} ms · pieces {tm.get('piece_detection_ms', 0):.0f} ms · "
                 f"CNN {tm.get('cnn_ms', 0):.0f} ms · Stockfish {tm.get('stockfish_ms', 0):.0f} ms")
        status.update(label=f"Analysis complete in {time.time() - t0:.1f} s", state="complete", expanded=False)
    st.session_state["analysis"] = {"res": res, "name": name, "sample": sample, "orig": res["fen"]["fen"]}
    st.session_state.pop("moves_override", None)


# --------------------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------------------
def _visuals(res: dict, name: str):
    ui.section("Computer vision results", "All four views are produced from your photo by the trained models.")
    imgs = res["images"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### A · Original image with detections")
        st.image(imgs["detections"], width="stretch")
        st.caption("Red dots: detected corners · green: corner names · blue: board outline · yellow: piece boxes "
                   "(grey = not used) · orange dot: piece base used for square mapping.")
    with c2:
        st.markdown("#### B · Perspective-corrected board")
        st.image(imgs["warped"], width="stretch")
        st.caption("OpenCV homography from the 4 corners (chess_pipeline.warp_board, 800×800, a8 top-left).")
    st.markdown("#### C · Labeled perspective-corrected board")
    st.image(imgs["labeled"], width="stretch")
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("⬇ Download labeled board (PNG)", ui.data_uri_bytes(imgs["labeled"]),
                       file_name=f"{name.rsplit('.', 1)[0]}_labeled_board.png", mime="image/png", width="stretch")
    d2.download_button("⬇ Download detections (JPG)", ui.data_uri_bytes(imgs["detections"]),
                       file_name=f"{name.rsplit('.', 1)[0]}_detections.jpg", mime="image/jpeg", width="stretch")
    st.caption("Each label shows colour, piece, square and the YOLO confidence of the detection that produced that "
               "square. Squares are assigned from the base of the piece (orange dot), not its top, so tall pieces "
               "that lean into neighbouring squares are still placed correctly. Use the download for full-size zoom.")


def _fen_card(res: dict, a: dict):
    fen = res["fen"]
    ui.section("FEN representation")
    c1, c2 = st.columns([1.6, 1])
    with c1:
        st.markdown("**Generated FEN**")
        st.code(fen["fen"], language=None)
        st.markdown(
            (ui.badge("✓ Valid position", "ok") if fen["valid"] else ui.badge("✗ Invalid position", "bad"))
            + " " + ui.badge(SIDE_LABEL[fen["side_to_move"]], "gold")
            + (" " + ui.badge("Check", "warn") if fen.get("is_check") else "")
            + (" " + ui.badge(f"Game over: {fen['game_over_reason']}", "warn") if fen.get("is_game_over") else ""),
            unsafe_allow_html=True)
        if not fen["valid"]:
            st.error("**Validation errors:**\n\n" + "\n".join(f"- {p}" for p in fen["problem_messages"]) +
                     "\n\nThe recognition results are shown, but move recommendations are withheld because they "
                     "would be misleading for an impossible position.")
        st.markdown('<div class="cv-note" style="margin-top:.6rem">A single photo cannot reliably tell the side to move, '
                    'castling rights, en passant availability or the move counters. Side to move comes from your '
                    'selection; castling uses the notebook rule (granted only when king and rook are on their '
                    'starting squares); en passant is "-" and counters are "0 1" unless changed in Advanced settings.'
                    '</div>', unsafe_allow_html=True)
    with c2:
        pc = fen["piece_counts"]
        ui.kpi_row([("Pieces", str(pc["total"]), ""), ("White", str(pc["white"]), ""), ("Black", str(pc["black"]), "")])
        st.write("")
        with st.form("fen_edit"):
            st.markdown("**Re-evaluate moves with different metadata**")
            new_side = st.radio("Side to move", ["w", "b"], index=0 if fen["side_to_move"] == "w" else 1,
                                format_func=lambda s: SIDE_LABEL[s], horizontal=True)
            new_c = st.text_input("Castling", fen["castling"])
            new_ep = st.text_input("En passant", fen["en_passant"])
            if st.form_submit_button("Update moves"):
                f = f"{fen['placement']} {new_side} {new_c.strip() or '-'} {new_ep.strip() or '-'} {fen['halfmove']} {fen['fullmove']}"
                try:
                    st.session_state["moves_override"] = api.moves(f)
                except api.BackendError as e:
                    st.error(str(e))


def _pieces_table(res: dict, name: str):
    ui.section("Detected pieces", "Every piece assigned to a square, with the confidence of the YOLO detection "
                                  "that produced it.")
    df = pd.DataFrame([{"Icon": p["icon"], "Piece": p["piece"], "Color": p["color"], "Square": p["square"],
                        "Confidence (%)": round(p["confidence"] * 100, 1)} for p in res["pieces"]])
    if df.empty:
        st.info("No pieces were assigned to the board.")
        return
    f1, f2 = st.columns(2)
    types = f1.multiselect("Filter by piece type", sorted(df["Piece"].unique()))
    colors = f2.multiselect("Filter by color", ["White", "Black"])
    mask = pd.Series(True, index=df.index)
    if types:
        mask &= df["Piece"].isin(types)
    if colors:
        mask &= df["Color"].isin(colors)
    view = df[mask]
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"Confidence (%)": st.column_config.ProgressColumn(
                     "Confidence", format="%.1f%%", min_value=0, max_value=100)})
    stem = name.rsplit(".", 1)[0]
    d1, d2, d3, _ = st.columns([1, 1, 1.3, 1.2])
    d1.download_button("⬇ CSV", df.to_csv(index=False).encode("utf-8"), f"{stem}_pieces.csv", "text/csv", width="stretch")
    d2.download_button("⬇ JSON", json.dumps(res["pieces"], indent=2, ensure_ascii=False).encode("utf-8"),
                       f"{stem}_pieces.json", "application/json", width="stretch")
    slim = {k: v for k, v in res.items() if k != "images"}
    d3.download_button("⬇ Full analysis (JSON)", json.dumps(slim, indent=2, ensure_ascii=False).encode("utf-8"),
                       f"{stem}_analysis.json", "application/json", width="stretch")
    other = [d for d in res["detections"] if d["status"] != "assigned"]
    if other:
        with st.expander(f"{len(other)} detection(s) not used in the FEN"):
            st.dataframe(pd.DataFrame([{"Piece": f"{d['color']} {d['piece']}", "Confidence (%)": round(d["confidence"] * 100, 1),
                                        "Square": d["square"] or "-",
                                        "Reason": "another detection on this square was more confident"
                                        if d["status"] == "duplicate_suppressed" else "base point outside the board"}
                                       for d in other]), hide_index=True, width="stretch")


def _digital_board(res: dict, mv: dict):
    ui.section("Digital chessboard reconstruction")
    fen = mv["fen"]["fen"]
    options = [("none", "Recognised position only", None)]
    for m in mv["stockfish"]["moves"]:
        options.append((f"sf{m['rank']}", f"Stockfish #{m['rank']}: {m['san']}", m["uci"]))
    for m in mv["cnn"]["moves"]:
        options.append((f"cnn{m['rank']}", f"CNN #{m['rank']}: {m['san']} ({m['probability'] * 100:.1f}%)", m["uci"]))
    c1, c2 = st.columns([1.2, 1])
    with c2:
        default = 1 if len(options) > 1 else 0
        key = st.radio("Preview a move", [o[0] for o in options], index=default,
                       format_func=lambda k: next(o[1] for o in options if o[0] == k))
        uci = next(o[2] for o in options if o[0] == key)
        after = st.toggle("Show the position after the move", value=False, disabled=uci is None,
                          help="The recognised position itself is never changed; this is only a preview.")
        flip = st.toggle("View from Black's side", value=False)
        st.markdown('<div class="cv-note">Highlighted squares mark the move\'s source and destination; the gold '
                    'arrow shows its direction.</div>', unsafe_allow_html=True)
    with c1:
        ui.svg(board_svg(fen, uci, flipped=flip, after=after, size=520))


def _move_sections(mv: dict):
    cnn, sf, comp = mv["cnn"], mv["stockfish"], mv["comparison"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("## 🧠 AI Human Move Prediction")
        st.markdown('<div class="cv-note">Our CNN policy network (trained in this project on ~1M positions from '
                    'Lichess games) predicts what a <b>human player</b> would most likely play. It models human '
                    'behaviour, not the objectively strongest move. Percentages are the model\'s probabilities over '
                    'legal moves, not detection confidence or accuracy.</div>', unsafe_allow_html=True)
        st.write("")
        if cnn["moves"]:
            cnn_move_cards(cnn["moves"])
        else:
            st.warning(cnn.get("message") or "No prediction available.")
    with c2:
        st.markdown("## ⚙ Stockfish Strategic Analysis")
        st.markdown('<div class="cv-note">Stockfish is an open-source chess engine (not a model trained in this '
                    'project). It searches the position and recommends the strongest moves.</div>',
                    unsafe_allow_html=True)
        st.write("")
        if sf["moves"]:
            stockfish_move_cards(sf["moves"])
            st.caption(EVAL_HELP + (f" Engine: {sf.get('engine')}, {sf.get('think_time_s')} s per position." if sf.get("engine") else ""))
        elif not sf["available"]:
            st.warning(f"**Stockfish is not available.** {sf.get('message') or ''}")
            help_ = sf.get("install_help") or {}
            st.markdown("\n".join(f"- **{k.title()}**: {v}" for k, v in help_.items()))
        else:
            st.warning(sf.get("message") or "No recommendation available.")

    ui.section("CNN vs Stockfish", "Human-likeness versus engine strength.")
    if not comp["available"]:
        st.info(comp.get("message") or "Comparison unavailable.")
        return
    c, s = comp["cnn_top"], comp["stockfish_top"]
    same = comp["same_move"]
    k1, k2, k3 = st.columns(3)
    k1.markdown(ui.kpi("Most likely human move (CNN)", c["san"], f"probability {c['probability'] * 100:.1f}%"
                       + (f" · Stockfish eval {comp['cnn_top_eval_text']}" if comp.get("cnn_top_eval_text") else "")),
                unsafe_allow_html=True)
    from frontend.components.chess_widgets import eval_caption, eval_text
    k2.markdown(ui.kpi("Strongest move (Stockfish)", s["san"], f"eval {eval_text(s)} · {eval_caption(s)}"),
                unsafe_allow_html=True)
    k3.markdown(ui.kpi("Same move?", "Yes ✓" if same else "No",
                       "Stockfish's best is in the CNN top-3" if comp["stockfish_best_in_cnn_top3"]
                       else "Stockfish's best is not in the CNN top-3"), unsafe_allow_html=True)
    st.markdown('<div class="cv-note" style="margin-top:.7rem">The CNN learned from what people actually played, '
                'including mistakes and habits, so it answers <i>"what will my opponent probably do?"</i>. Stockfish '
                'calculates many moves ahead and answers <i>"what is objectively best?"</i>. When they agree, the '
                'natural move is also the strong one; when they differ, the position may contain a non-obvious '
                'idea or a common human trap.</div>', unsafe_allow_html=True)


def render():
    if not ui.backend_banner(api.health()):
        return
    _input_panel()
    a = st.session_state.get("analysis")
    if not a:
        return
    res = a["res"]
    mv = st.session_state.get("moves_override") or {"fen": res["fen"], "cnn": res["cnn"],
                                                    "stockfish": res["stockfish"], "comparison": res["comparison"]}
    tm = res["timings_ms"]
    st.write("")
    ui.kpi_row([("Pieces recognised", str(res["fen"]["piece_counts"]["total"]), f"of {len(res['detections'])} detections"),
                ("Position", "Valid" if mv["fen"]["valid"] else "Invalid", SIDE_LABEL[mv["fen"]["side_to_move"]]),
                ("Corners", "4 detected" if not any(c["estimated"] for c in res["corners"]) else "3 + 1 estimated", ""),
                ("Total time", f"{tm.get('total_ms', 0) / 1000:.2f} s", f"on {res['settings_used'].get('device', '').upper()}")])
    for n in res.get("notes", [])[1:]:
        st.info(n)
    _visuals(res, a["name"])
    _fen_card(res, a)
    if st.session_state.get("moves_override"):
        st.success(f"Moves re-evaluated for `{mv['fen']['fen']}`")
        if not mv["fen"]["valid"]:
            st.error("This FEN is not valid: " + "; ".join(mv["fen"]["problem_messages"]))
    _digital_board(res, mv)
    _pieces_table(res, a["name"])
    ui.section("Move analysis")
    _move_sections(mv)
    sample = a.get("sample")
    if sample and sample.get("ground_truth_fen"):
        gt = sample["ground_truth_fen"].split()[0]
        ok = gt == res["fen"]["placement"]
        ui.section("Ground-truth check (dataset sample)")
        st.markdown(f"Ground truth: `{gt}`  \nRecognised: `{res['fen']['placement']}`  \n"
                    + (ui.badge("Exact match", "ok") if ok else ui.badge("Differs from ground truth", "warn")),
                    unsafe_allow_html=True)
