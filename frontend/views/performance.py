from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from frontend.components import api, ui

AX = dict(labelColor="#c9cfdb", titleColor="#9aa3b5", gridColor="#25304a", domainColor="#3a4560", tickColor="#3a4560")


def _bar_compare(df: pd.DataFrame, x: str, y: str, color: str, colors: list[str], title: str):
    """Grouped bars, 2 series, legend + direct value labels."""
    order = list(dict.fromkeys(df[color]))
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset(f"{color}:N", sort=order),
        y=alt.Y(f"{y}:Q", title="%", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color(f"{color}:N", sort=order, scale=alt.Scale(domain=order, range=colors),
                        legend=alt.Legend(orient="top", title=None, labelColor="#ece6d6")),
        tooltip=[alt.Tooltip(f"{color}:N", title="Model"), alt.Tooltip(f"{x}:N", title="Metric"),
                 alt.Tooltip(f"{y}:Q", title="%", format=".2f")])
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
    text = base.mark_text(dy=-8, color="#ece6d6", fontSize=12).encode(text=alt.Text(f"{y}:Q", format=".2f"))
    ch = (bars + text).properties(height=300, title=alt.TitleParams(title, color="#e8cf7a", anchor="start"))
    return ch.configure_axis(**AX).configure_view(stroke=None).configure(background="transparent")


def render():
    st.markdown("# Model Performance")
    st.markdown('<div class="cv-note">All numbers below come from the executed project notebook '
                '(<code>results.json</code> and the notebook\'s printed outputs). Nothing is estimated.</div>',
                unsafe_allow_html=True)
    try:
        m = api.metrics()
    except api.BackendError as e:
        st.error(str(e))
        return
    rj, nb = m.get("results_json") or {}, m.get("notebook") or {}
    rec = rj.get("recognition_test", {})
    full = rec.get("(B) full pipeline", {})
    gtc = rec.get("(A) GT corners + our pieces", {})
    pol = rj.get("policy_test", {})
    cnn, mlp = pol.get("our CNN policy", {}), pol.get("MLP baseline (FestinBiju)", {})
    ds = nb.get("dataset", {})

    st.warning("**Dataset test performance, not real-world performance.** These results were measured on the "
               f"held-out ChessReD2K test games {ds.get('test_games', '')} ({ds.get('test_images', '?')} photos). The test "
               "games were never seen in training, but they use the same board, piece set and room as the training "
               "photos. " + nb.get("real_world", {}).get("note", ""), icon="🧪")

    ui.section("End-to-end board recognition", "Full pipeline (corner model + piece model) on the test games.")
    ui.kpi_row([("Square accuracy", f"{full.get('square accuracy %', '—')}%", "64 squares per board"),
                ("Complete-board accuracy", f"{full.get('board match %', '—')}%", "all 64 squares correct"),
                ("Boards with ≤1 error", f"{full.get('boards with <=1 error %', '—')}%", ""),
                ("Valid FEN", f"{full.get('valid FEN %', '—')}%", f"mean errors/board {full.get('mean errors / board', '—')}")])
    st.caption(f"With ground-truth corners + our piece model the numbers are identical "
               f"({gtc.get('square accuracy %')}% / {gtc.get('board match %')}%), i.e. the corner model adds no "
               f"measurable error. BASE_FRAC = {rj.get('base_frac')}, orientation fix = {rj.get('use_orientation_fix')}.")

    cd, pdet = nb.get("corner_detection", {}), nb.get("piece_detection", {})
    c1, c2 = st.columns(2)
    with c1:
        ui.section("Corner detection", cd.get("model", ""))
        ui.kpi_row([("Mean corner error", f"{cd.get('test_mean_corner_error_pct_of_board_side')}%", "of board side (test)"),
                    ("Orientation correct", f"{cd.get('test_orientation_correct_pct')}%", "a8 found at a8"),
                    ("Boards found", f"{cd.get('test_images', 0) - cd.get('test_board_not_found', 0)}/{cd.get('test_images')}", "")])
        st.caption(f"Validation mAP50 {cd.get('val_mAP50')} · mAP50-95 {cd.get('val_mAP50_95')} · "
                   f"{cd.get('test_images_error_below_quarter_square_pct')}% of test images with error < ¼ square.")
    with c2:
        ui.section("Piece detection", pdet.get("model", ""))
        ui.kpi_row([("Test mAP50", f"{pdet.get('test_mAP50')}", ""), ("Test mAP50-95", f"{pdet.get('test_mAP50_95')}", ""),
                    ("Precision / Recall", f"{pdet.get('test_precision')} / {pdet.get('test_recall')}", f"{pdet.get('test_instances')} pieces")])
        if pdet.get("per_class"):
            with st.expander("Per-class AP (test)"):
                names = {"P": "White Pawn", "R": "White Rook", "N": "White Knight", "B": "White Bishop", "Q": "White Queen",
                         "K": "White King", "p": "Black Pawn", "r": "Black Rook", "n": "Black Knight",
                         "b": "Black Bishop", "q": "Black Queen", "k": "Black King"}
                st.dataframe(pd.DataFrame([{"Class": names[r["class"]], "AP50": r["AP50"], "AP50-95": r["AP50_95"]}
                                           for r in pdet["per_class"]]), hide_index=True, width="stretch")

    ui.section("Human move prediction (CNN vs MLP baseline)",
               nb.get("policy", {}).get("data", "") + ". Accuracy = the human's actual move is the model's top-1 / in its top-3.")
    if cnn and mlp:
        df = pd.DataFrame([{"Metric": "Top-1 accuracy", "Model": "Our CNN policy", "Value": cnn["top-1 %"]},
                           {"Metric": "Top-1 accuracy", "Model": "MLP baseline", "Value": mlp["top-1 %"]},
                           {"Metric": "Top-3 accuracy", "Model": "Our CNN policy", "Value": cnn["top-3 %"]},
                           {"Metric": "Top-3 accuracy", "Model": "MLP baseline", "Value": mlp["top-3 %"]}])
        a, b = st.columns([1.5, 1])
        with a:
            st.altair_chart(_bar_compare(df, "Metric", "Value", "Model", [ui.CHART_OURS, ui.CHART_OTHER],
                                         "Predicting the human move on held-out games"), width="stretch")
        with b:
            ui.kpi_row([("CNN top-1", f"{cnn['top-1 %']}%", f"MLP {mlp['top-1 %']}%")])
            st.write("")
            ui.kpi_row([("CNN top-3", f"{cnn['top-3 %']}%", f"MLP {mlp['top-3 %']}%")])
            ag = nb.get("policy", {}).get("stockfish_agreement")
            if ag:
                st.write("")
                ui.kpi_row([("Agrees with Stockfish", f"{ag['top1_pct']}%", f"best move in CNN top-3: {ag['in_top3_pct']}% (n={ag['n_positions']})")])
        with st.expander("Table view"):
            st.dataframe(df.pivot(index="Metric", columns="Model", values="Value"), width="stretch")

    md = nb.get("move_detection", {})
    ui.section("Move detection between two photos", "Consecutive test photos with a ground-truth move.")
    ui.kpi_row([("Pairs evaluated", str(rj.get("move_detection_pairs", md.get("pairs", "—"))), "results.json"),
                ("Accuracy, side known", f"{md.get('accuracy_turn_known_pct', '—')}%", "notebook cell 38"),
                ("Accuracy, side unknown", f"{md.get('accuracy_turn_unknown_pct', '—')}%", "notebook cell 38")])

    bf = nb.get("base_frac_tuning", {})
    if bf.get("rows"):
        ui.section("BASE_FRAC tuning (square-mapping geometry)",
                   "Ground-truth corners and boxes on the training split: how far above the box bottom the piece base is.")
        d = pd.DataFrame(bf["rows"])
        ch = alt.Chart(d).mark_line(color=ui.CHART_OURS, strokeWidth=2, point=alt.OverlayMarkDef(size=70, color=ui.CHART_OURS)).encode(
            x=alt.X("base_frac:Q", title="BASE_FRAC"), y=alt.Y("board_match:Q", title="Complete-board match %", scale=alt.Scale(domain=[70, 100])),
            tooltip=[alt.Tooltip("base_frac:Q", format=".2f"), alt.Tooltip("square_acc:Q", title="square acc %"),
                     alt.Tooltip("board_match:Q", title="board match %")]).properties(height=260)
        st.altair_chart(ch.configure_axis(**AX).configure_view(stroke=None).configure(background="transparent"), width="stretch")
        st.caption(f"Chosen value: {bf.get('chosen')} (first value with 100% on the tuning images).")

    with st.expander("Raw metric files"):
        st.json(m)
