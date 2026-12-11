from __future__ import annotations

import streamlit as st

from frontend.components import api, ui

STATUS = {
    "exact": ("Move detected", "ok"),
    "probable": ("Probable move (minor recognition noise)", "warn"),
    "undetermined": ("Move could not be determined", "bad"),
    "no_change": ("No change between the photos", "gold"),
}


def _pick(label: str, key: str, samples: list[dict], default_id: str | None):
    st.markdown(f"#### {label}")
    mode = st.radio("Source", ["Upload", "Sample"], horizontal=True, key=f"{key}_mode",
                    index=1 if default_id else 0, label_visibility="collapsed")
    if mode == "Upload":
        up = st.file_uploader(f"{label} photo", type=["jpg", "jpeg", "png", "webp", "bmp"], key=f"{key}_up")
        if up:
            st.image(up.getvalue(), width="stretch")
            return up.getvalue(), up.name
        return None, None
    if not samples:
        st.info("No samples installed (run scripts/prepare_samples.py).")
        return None, None
    ids = [s["id"] for s in samples]
    names = {s["id"]: s["title"] for s in samples}
    sid = st.selectbox(f"{label} sample", ids, index=ids.index(default_id) if default_id in ids else 0,
                       format_func=lambda i: names[i], key=f"{key}_sel")
    try:
        b = api.sample_bytes(sid)
    except api.BackendError as e:
        st.error(str(e))
        return None, None
    st.image(b, width="stretch")
    return b, next(s["file"] for s in samples if s["id"] == sid)


def _summary(col, title: str, s: dict):
    with col:
        st.markdown(f"### {title}")
        if s.get("detections_image"):
            st.image(s["detections_image"], width="stretch")
        if s.get("labeled_image"):
            with st.expander("Labeled perspective-corrected board"):
                st.image(s["labeled_image"], width="stretch")
        if s.get("board_svg"):
            ui.svg(s["board_svg"], 380)
        st.code(s["fen"]["fen"], language=None)
        pc = s["fen"]["piece_counts"]
        st.markdown((ui.badge("valid", "ok") if s["fen"]["valid"] else ui.badge("invalid: " + ", ".join(s["fen"]["problems"]), "bad"))
                    + f" &nbsp;<span class='cv-note'>{pc['total']} pieces ({pc['white']} white, {pc['black']} black)</span>",
                    unsafe_allow_html=True)


def render():
    st.markdown("# Move Detection")
    st.markdown('<div class="cv-note">Upload two consecutive photos of the same game. Both are recognised, and the '
                'notebook\'s <code>detect_move</code> searches every legal move of the first position for the one that '
                'best explains the second. A move is only reported when it explains the change (at most 2 squares '
                'of recognition noise).</div>', unsafe_allow_html=True)
    if not ui.backend_banner(api.health()):
        return
    data = {}
    try:
        data = api.samples()
    except api.BackendError:
        pass
    samples, pairs = data.get("samples", []), data.get("move_pairs", [])
    pb, pa = None, None
    if pairs:
        labels = {i: p.get("title", f"{p['before']} → {p['after']}") for i, p in enumerate(pairs)}
        pick = st.selectbox("Use a consecutive sample pair (optional)", [None] + list(labels),
                            format_func=lambda i: "— choose your own images —" if i is None else labels[i])
        if pick is not None:
            pb, pa = pairs[pick]["before"], pairs[pick]["after"]
            if pairs[pick].get("ground_truth_move"):
                st.caption(f"Ground-truth move for this pair: **{pairs[pick]['ground_truth_move']}**")
    c1, c2 = st.columns(2)
    with c1:
        before, bname = _pick("Before", "before", samples, pb)
    with c2:
        after, aname = _pick("After", "after", samples, pa)
    turn = st.radio("Side that made the move", ["auto", "w", "b"], horizontal=True,
                    format_func={"auto": "Unknown (try both)", "w": "White", "b": "Black"}.get)
    if st.button("🔁 Detect Move", type="primary", disabled=not (before and after)):
        with st.spinner("Recognising both boards and searching for the move…"):
            try:
                st.session_state["move_res"] = api.detect_move(before, bname, after, aname, turn)
            except api.BackendError as e:
                st.session_state.pop("move_res", None)
                st.error(str(e))
    res = st.session_state.get("move_res")
    if not res:
        return
    ui.section("Recognised positions")
    a, b = st.columns(2)
    _summary(a, "Before", res["before"])
    _summary(b, "After", res["after"])

    ui.section("Detected move")
    label, kind = STATUS[res["status"]]
    st.markdown(ui.badge(label, kind), unsafe_allow_html=True)
    st.write(res["message"])
    m = res.get("move")
    if m:
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(ui.kpi("SAN", m["san"], f"{'White' if m['turn'] == 'w' else 'Black'} moved"), unsafe_allow_html=True)
        k2.markdown(ui.kpi("UCI", m["uci"], ""), unsafe_allow_html=True)
        k3.markdown(ui.kpi("From → To", f"{m['from_square']} → {m['to_square']}",
                           f"{m.get('color') or ''} {m.get('piece') or ''}"), unsafe_allow_html=True)
        k4.markdown(ui.kpi("Legal", "Yes ✓" if m["legal"] else "No",
                           f"{m['mismatches']} unexplained square(s)"), unsafe_allow_html=True)
        if res.get("move_board_svg"):
            st.write("")
            ui.svg(res["move_board_svg"], 480)
    elif res.get("closest_candidate"):
        cc = res["closest_candidate"]
        with st.expander("Diagnostic: closest candidate (NOT reported as the detected move)"):
            st.write(f"{cc['san']} ({cc['uci']}) would still leave {cc['mismatches']} square(s) unexplained.")
    if res["changed_squares"]:
        with st.expander(f"{len(res['changed_squares'])} square(s) changed between the photos"):
            st.dataframe([{"Square": d["square"], "Before": d["before"] or "empty", "After": d["after"] or "empty"}
                          for d in res["changed_squares"]], hide_index=True, width="stretch")
