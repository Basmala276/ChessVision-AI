"""Shared styling and small UI building blocks."""
from __future__ import annotations

import base64
import html

import streamlit as st

GOLD = "#d4af37"
IVORY = "#ece6d6"
NAVY = "#0b1120"
PANEL = "#131c2e"
CHART_OURS = "#b8862e"     # validated categorical pair on the dark surface
CHART_OTHER = "#4f7fe0"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap');
:root { --gold:#d4af37; --gold-soft:#e8cf7a; --ivory:#ece6d6; --muted:#9aa3b5; --panel:#131c2e;
        --panel2:#18233a; --line:rgba(212,175,55,.22); --ok:#3fb27f; --bad:#e5604f; --warn:#e3a33a; }
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Inter', system-ui, -apple-system, Segoe UI, sans-serif; }
h1, h2, h3, .cv-serif { font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important; letter-spacing:.2px; }
h1 { color: var(--ivory); } h2, h3 { color: var(--gold-soft); }
.block-container { padding-top: 2.2rem; max-width: 1320px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0d1526 0%,#0a1020 100%); border-right:1px solid var(--line); }
section[data-testid="stSidebar"] * { color: var(--ivory); }
.cv-brand { display:flex; align-items:center; gap:.6rem; padding:.2rem 0 .8rem 0; }
.cv-brand .logo { font-size:2rem; color:var(--gold); line-height:1; }
.cv-brand .name { font-family:'Playfair Display',Georgia,serif; font-size:1.35rem; font-weight:700; color:var(--ivory); }
.cv-brand .tag { font-size:.72rem; color:var(--muted); }
.cv-hero { position:relative; border-radius:22px; padding:2.6rem 2.4rem; overflow:hidden;
  background: radial-gradient(1200px 400px at 10% -10%, rgba(212,175,55,.18), transparent 60%),
              linear-gradient(135deg,#111a2e 0%,#0b1120 60%,#141c2f 100%);
  border:1px solid var(--line); }
.cv-hero:after { content:""; position:absolute; right:-40px; top:-40px; width:340px; height:340px; opacity:.07;
  background-image: conic-gradient(#ece6d6 90deg, transparent 90deg 180deg, #ece6d6 180deg 270deg, transparent 270deg);
  background-size: 60px 60px; transform: rotate(12deg); }
.cv-hero h1 { font-size:3rem; margin:0 0 .4rem 0; }
.cv-hero .sub { font-size:1.2rem; color:var(--gold-soft); margin-bottom:1rem; font-family:'Playfair Display',Georgia,serif; }
.cv-hero p { color:#c9cfdb; max-width:760px; font-size:1.02rem; }
.cv-card { background: linear-gradient(180deg,var(--panel2),var(--panel)); border:1px solid var(--line);
  border-radius:16px; padding:1.1rem 1.2rem; margin-bottom:1rem; box-shadow: 0 6px 24px rgba(0,0,0,.25); }
.cv-card h4 { margin:.1rem 0 .5rem 0; color:var(--gold-soft); font-family:'Playfair Display',Georgia,serif; font-size:1.12rem; }
.cv-card p, .cv-card li { color:#c9cfdb; font-size:.93rem; }
.cv-feature .icon { font-size:1.7rem; color:var(--gold); }
.cv-kpi { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:.9rem 1rem; height:100%; }
.cv-kpi .v { font-size:1.75rem; font-weight:600; color:var(--ivory); font-family:'Playfair Display',Georgia,serif; }
.cv-kpi .l { font-size:.8rem; color:var(--muted); text-transform:uppercase; letter-spacing:.06em; }
.cv-kpi .s { font-size:.78rem; color:var(--muted); margin-top:.15rem; }
.cv-badge { display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.8rem; font-weight:600; }
.cv-ok { background:rgba(63,178,127,.15); color:#6fd3a5; border:1px solid rgba(63,178,127,.45); }
.cv-bad { background:rgba(229,96,79,.14); color:#f08a7b; border:1px solid rgba(229,96,79,.45); }
.cv-warn { background:rgba(227,163,58,.14); color:#f0bd66; border:1px solid rgba(227,163,58,.45); }
.cv-gold { background:rgba(212,175,55,.14); color:var(--gold-soft); border:1px solid var(--line); }
.cv-flow { display:flex; flex-wrap:wrap; gap:.5rem; align-items:stretch; }
.cv-step { flex:1 1 110px; min-width:110px; background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:.8rem .8rem; position:relative; }
.cv-step .n { color:var(--gold); font-weight:700; font-size:.8rem; }
.cv-step .t { color:var(--ivory); font-weight:600; font-size:.95rem; margin:.15rem 0; }
.cv-step .d { color:var(--muted); font-size:.8rem; }
.cv-move { display:flex; align-items:center; gap:.9rem; background:var(--panel); border:1px solid var(--line);
  border-radius:14px; padding:.75rem 1rem; margin-bottom:.6rem; }
.cv-move.best { border-color: var(--gold); box-shadow: 0 0 0 1px rgba(212,175,55,.35) inset; }
.cv-move .rank { font-family:'Playfair Display',Georgia,serif; color:var(--gold); font-size:1.4rem; width:1.8rem; text-align:center; }
.cv-move .san { font-size:1.35rem; font-weight:700; color:var(--ivory); min-width:4.2rem; }
.cv-move .meta { color:var(--muted); font-size:.82rem; line-height:1.35; flex:1; }
.cv-move .val { font-weight:700; color:var(--ivory); font-size:1.05rem; text-align:right; min-width:5.5rem; }
.cv-bar { height:8px; border-radius:6px; background:#26324b; overflow:hidden; margin-top:.35rem; }
.cv-bar > span { display:block; height:100%; border-radius:6px; background:linear-gradient(90deg,#b8862e,#e8cf7a); }
.cv-board svg { width:100%; height:auto; max-width:520px; border-radius:10px; }
.cv-note { color:var(--muted); font-size:.85rem; }
.cv-section { margin-top:1.6rem; padding-top:.4rem; border-top:1px solid var(--line); }
div[data-testid="stFileUploaderDropzone"] { background: var(--panel); border:1.5px dashed rgba(212,175,55,.45); border-radius:14px; }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] { background: linear-gradient(135deg,#d4af37,#b8862e);
  color:#141414; border:0; font-weight:700; border-radius:12px; }
.stButton > button { border-radius:12px; }
div[data-testid="stImage"] img { border-radius:12px; }
@media (max-width: 760px) { .cv-hero h1 { font-size:2.1rem; } .cv-hero { padding:1.6rem 1.2rem; } .cv-move .san { min-width:3rem; } }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(s) -> str:
    return html.escape(str(s))


def card(title: str, body_html: str, extra_class: str = "") -> None:
    st.markdown(f'<div class="cv-card {extra_class}"><h4>{esc(title)}</h4>{body_html}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="cv-kpi"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>'
            + (f'<div class="s">{esc(sub)}</div>' if sub else "") + "</div>")


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for c, (l, v, s) in zip(cols, items):
        c.markdown(kpi(l, v, s), unsafe_allow_html=True)


def badge(text: str, kind: str = "gold") -> str:
    return f'<span class="cv-badge cv-{kind}">{esc(text)}</span>'


def svg(svg_markup: str, max_width: int = 520) -> None:
    st.markdown(f'<div class="cv-board" style="max-width:{max_width}px">{svg_markup}</div>', unsafe_allow_html=True)


def data_uri_bytes(uri: str) -> bytes:
    return base64.b64decode(uri.split(",", 1)[1])


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="cv-section"></div>', unsafe_allow_html=True)
    st.markdown(f"## {title}")
    if subtitle:
        st.markdown(f'<div class="cv-note">{subtitle}</div>', unsafe_allow_html=True)


def backend_banner(h: dict | None) -> bool:
    if h is None:
        st.error("The ChessVision AI backend is not reachable. Start it in another terminal with:\n\n"
                 "`uvicorn backend.main:app --host 127.0.0.1 --port 8000`", icon="🔌")
        return False
    if not h.get("vision_ready"):
        st.error("The backend is running but the YOLO models are not loaded. Check that `models/corners_best.pt` "
                 "and `models/pieces_best.pt` exist (see the Model status panel in the sidebar).", icon="⚠️")
        return False
    return True


def sidebar_status(h: dict | None) -> None:
    with st.sidebar:
        st.markdown("---")
        if h is None:
            st.markdown(badge("Backend offline", "bad"), unsafe_allow_html=True)
            return
        rows = [("Corner YOLO + Piece YOLO", h["vision_ready"]), ("CNN move policy", h["policy_ready"]),
                ("Stockfish engine", h["stockfish_ready"])]
        html_rows = "".join(f'<div style="margin:.25rem 0;font-size:.86rem">'
                            f'<span style="color:{"#3fb27f" if ok else "#e5604f"} !important">●</span>&nbsp; {esc(n)}'
                            f'<span style="color:#9aa3b5 !important;font-size:.75rem"> · {"ready" if ok else "unavailable"}</span></div>'
                            for n, ok in rows)
        st.markdown(f'<div style="font-size:.8rem;color:#9aa3b5;margin-bottom:.3rem">SYSTEM STATUS · '
                    f'{esc(h["device"].upper())}</div>{html_rows}', unsafe_allow_html=True)
