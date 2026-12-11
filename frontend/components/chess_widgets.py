"""Chess-specific display widgets (pure presentation: no model inference here)."""
from __future__ import annotations

import chess
import chess.svg
import streamlit as st

from frontend.components.ui import esc

BOARD_COLORS = {
    "square light": "#efe6d2", "square dark": "#8b6b4a",
    "square light lastmove": "#e8c96b", "square dark lastmove": "#c49a3a",
    "margin": "#111827", "coord": "#d4af37",
}
ICONS = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
         "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}


def board_svg(fen: str, move_uci: str | None = None, flipped: bool = False, size: int = 480,
              after: bool = False, arrow_color: str = "#d4af37cc") -> str:
    board = chess.Board(fen)
    lastmove, arrows = None, []
    if move_uci:
        mv = chess.Move.from_uci(move_uci)
        lastmove = mv
        if after:
            board.push(mv)
        else:
            arrows = [chess.svg.Arrow(mv.from_square, mv.to_square, color=arrow_color)]
    return chess.svg.board(board, size=size, lastmove=lastmove, arrows=arrows, orientation=not flipped,
                           coordinates=True, colors=BOARD_COLORS)


def _move_meta(m: dict) -> str:
    bits = [f"{esc(m.get('color') or '')} {esc(m.get('piece') or '')}",
            f"{esc(m['from_square'])} → {esc(m['to_square'])}", f"UCI <code>{esc(m['uci'])}</code>"]
    tags = []
    if m.get("is_capture"):
        tags.append(f"captures {esc((m.get('captured_piece') or '').lower())}")
    if m.get("is_castling"):
        tags.append("castling")
    if m.get("promotion"):
        tags.append(f"promotes to {esc(m['promotion'].lower())}")
    if m.get("is_checkmate"):
        tags.append("checkmate")
    elif m.get("is_check"):
        tags.append("check")
    line = " · ".join(bits)
    if tags:
        line += "<br>" + ", ".join(tags)
    return line


def cnn_move_cards(moves: list[dict]) -> None:
    top = max((m["probability"] for m in moves), default=1) or 1
    for m in moves:
        p = m["probability"]
        st.markdown(
            f'<div class="cv-move{" best" if m["rank"] == 1 else ""}"><div class="rank">{m["rank"]}</div>'
            f'<div class="san">{esc(m["san"])}</div><div class="meta">{_move_meta(m)}'
            f'<div class="cv-bar" title="model probability"><span style="width:{max(2, p / top * 100):.1f}%"></span></div></div>'
            f'<div class="val">{p * 100:.1f}%<div class="cv-note" style="font-weight:400">probability</div></div></div>',
            unsafe_allow_html=True)


def eval_text(m: dict) -> str:
    if m.get("mate") is not None:
        k = m["mate"]
        return f"#{'+' if k > 0 else '-'}{abs(k)}"
    return f"{m['score_pawns_white']:+.2f}"


def eval_caption(m: dict) -> str:
    if m.get("mate") is not None:
        k = m["mate"]
        return f"mate in {abs(k)} for {'White' if k > 0 else 'Black'}"
    cp = m["score_cp_white"]
    return f"{cp:+d} cp (White's view)"


def stockfish_move_cards(moves: list[dict]) -> None:
    for m in moves:
        best = m["rank"] == 1
        pv = " ".join(m.get("pv_san") or [])
        st.markdown(
            f'<div class="cv-move{" best" if best else ""}"><div class="rank">{"★" if best else m["rank"]}</div>'
            f'<div class="san">{esc(m["san"])}</div><div class="meta">{_move_meta(m)}'
            + (f'<br>line: <i>{esc(pv)}</i>' if pv else "")
            + (f' · depth {m["depth"]}' if m.get("depth") else "")
            + f'</div><div class="val">{esc(eval_text(m))}<div class="cv-note" style="font-weight:400">'
              f'{esc(eval_caption(m))}</div></div></div>', unsafe_allow_html=True)


EVAL_HELP = ("Evaluations are from **White's point of view**: positive = White is better, negative = Black is "
             "better. 1.00 ≈ the value of one pawn (100 centipawns). `#+3` means White mates in 3, `#-2` means "
             "Black mates in 2.")
