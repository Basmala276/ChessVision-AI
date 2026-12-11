"""
Visualisations returned by the API.

A. draw_detections()      - original photo: red corner points, green corner names, blue board
                             outline (notebook `draw_corners`, cell 15) + yellow piece boxes (cell 40).
B. warped board            - `chess_pipeline.warp_board` (800x800, a8 top-left), unchanged.
C. draw_labeled_board()   - the warped photo with a label on every occupied square
                             (notebook `show_labeled_board`, cell 42), drawn with OpenCV/Pillow
                             instead of matplotlib so the server can return it as an image.
D. the digital board is rendered as SVG with python-chess (see `board_svg`).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import chess
import chess.svg
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.utils import chess_pipeline as cp

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
PIECE_NAMES = {"p": "Pawn", "r": "Rook", "n": "Knight", "b": "Bishop", "q": "Queen", "k": "King"}


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = True):
    names = (["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSans.ttf"])
    for n in names:
        p = FONT_DIR / n
        if p.exists():
            return ImageFont.truetype(str(p), size)
    for n in ("arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _label_name(sym: str) -> str:
    return f"{'White' if sym.isupper() else 'Black'} {PIECE_NAMES[sym.lower()]}"


# --------------------------------------------------------------------------------------
# A. original image with detections
# --------------------------------------------------------------------------------------
def draw_detections(img: np.ndarray, corners: np.ndarray, corner_info: list[dict], detections: list[dict],
                    show_labels: bool = True) -> np.ndarray:
    vis = img.copy()
    h = img.shape[0]
    t = max(2, h // 300)                      # notebook draw_corners thickness
    bt = max(2, h // 500)                     # notebook run_pipeline box thickness
    # yellow piece boxes (BGR (0,255,255)); dropped boxes in grey
    for d in detections:
        x0, y0, x1, y1 = (int(v) for v in d["box"])
        col = (0, 255, 255) if d["status"] == "assigned" else (160, 160, 160)
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, bt)
        ax, ay = d["anchor_img"]
        cv2.circle(vis, (int(ax), int(ay)), max(2, bt + 1), (0, 200, 255), -1)
    # blue board outline + red corner points + green names (notebook draw_corners)
    cv2.polylines(vis, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 0), t)
    for name, (x, y), info in zip(["a8", "h8", "h1", "a1"], corners, corner_info):
        cv2.circle(vis, (int(x), int(y)), 4 * t, (0, 0, 255), -1)
        label = name + (" (est.)" if info.get("estimated") else "")
        cv2.putText(vis, label, (int(x) + 5 * t, int(y) - 5 * t), cv2.FONT_HERSHEY_SIMPLEX, t * 0.6, (0, 255, 0), t)
    if show_labels and detections:
        pil = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil)
        fs = max(12, h // 90)
        f = _font(fs)
        for d in detections:
            x0, y0 = int(d["box"][0]), int(d["box"][1])
            txt = f"{d['symbol']} {d['conf'] * 100:.0f}%"
            l, tp, r, b = dr.textbbox((0, 0), txt, font=f)
            ty = max(0, y0 - (b - tp) - 6)
            fill = (255, 214, 0) if d["status"] == "assigned" else (170, 170, 170)
            dr.rectangle([x0, ty, x0 + (r - l) + 6, ty + (b - tp) + 6], fill=fill)
            dr.text((x0 + 3, ty + 3 - tp), txt, font=f, fill=(15, 20, 35))
        vis = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return vis


# --------------------------------------------------------------------------------------
# C. labelled perspective-corrected board
# --------------------------------------------------------------------------------------
def draw_labeled_board(img: np.ndarray, corners: np.ndarray, detections: list[dict], orientation_k: int = 0,
                       size: int = 1200, margin: int = 44, show_anchors: bool = True) -> np.ndarray:
    """Warped board + yellow borders on occupied squares + 'Black Queen / c3 | 93.1%' labels.

    The label sits in the lower part of the square (notebook: y = row + 0.82) because the
    square is chosen from the piece *base* (anchor point), not from the top of the piece,
    which perspective pushes into the squares behind it."""
    warped = cp.warp_board(img, corners, size)
    if orientation_k % 4:
        warped = np.ascontiguousarray(np.rot90(warped, orientation_k))
    s = size / 8
    navy, gold, ivory = (17, 24, 39), (212, 175, 55), (245, 240, 225)
    canvas = Image.new("RGB", (size + 2 * margin, size + 2 * margin), navy)
    canvas.paste(Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)), (margin, margin))
    dr = ImageDraw.Draw(canvas)
    # coordinates a-h / 8-1
    cf = _font(max(14, int(s * 0.16)))
    for j in range(8):
        fl, rk = "abcdefgh"[j], str(8 - j)
        cx = margin + (j + 0.5) * s
        cy = margin + (j + 0.5) * s
        for y in (margin / 2, size + 1.5 * margin):
            dr.text((cx, y), fl, font=cf, fill=gold, anchor="mm")
        for x in (margin / 2, size + 1.5 * margin):
            dr.text((x, cy), rk, font=cf, fill=gold, anchor="mm")
    f1 = _font(max(11, int(s * 0.105)))
    f2 = _font(max(11, int(s * 0.10)), bold=True)
    items = []
    for d in detections:
        if d["status"] != "assigned":
            continue
        sq = d["final_square"]
        r, c = cp.square_to_rc(sq)
        x0, y0 = margin + c * s, margin + r * s
        line1 = _label_name(d["symbol"])
        line2 = f"{sq} | {d['conf'] * 100:.1f}%"
        b1 = dr.textbbox((0, 0), line1, font=f1)
        b2 = dr.textbbox((0, 0), line2, font=f2)
        w = min(max(b1[2] - b1[0], b2[2] - b2[0]) + 10, s - 4)
        hgt = (b1[3] - b1[1]) + (b2[3] - b2[1]) + 12
        cx, cy = x0 + s / 2, y0 + 0.80 * s
        items.append((d, x0, y0, cx, cx - w / 2, cy - hgt / 2, w, hgt, line1, line2, b1, b2))
    # one translucent overlay for all label backgrounds
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for (_, _, _, _, bx0, by0, w, hgt, *_rest) in items:
        od.rounded_rectangle([bx0, by0, bx0 + w, by0 + hgt], radius=4, fill=(10, 12, 20, 215))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    dr = ImageDraw.Draw(canvas)
    for (d, x0, y0, cx, bx0, by0, w, hgt, line1, line2, b1, b2) in items:
        dr.rectangle([x0, y0, x0 + s, y0 + s], outline=(255, 230, 0), width=max(2, int(s / 45)))
        if show_anchors and orientation_k % 4 == 0:
            ax, ay = d["anchor_board"]
            px, py = margin + ax * s, margin + ay * s
            rr = max(3, int(s / 30))
            dr.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(255, 140, 0), outline=(0, 0, 0))
        dr.text((cx, by0 + 4 + (b1[3] - b1[1]) / 2), line1, font=f1, fill=ivory, anchor="mm")
        dr.text((cx, by0 + hgt - 4 - (b2[3] - b2[1]) / 2), line2, font=f2, fill=(255, 214, 90), anchor="mm")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------------------
# D. digital board
# --------------------------------------------------------------------------------------
BOARD_COLORS = {
    "square light": "#efe6d2", "square dark": "#8b6b4a",
    "square light lastmove": "#e8c96b", "square dark lastmove": "#c49a3a",
    "margin": "#111827", "coord": "#d4af37",
}


def board_svg(fen: str, move_uci: str | None = None, flipped: bool = False, size: int = 480,
              arrow_color: str = "#d4af37cc") -> str:
    board = chess.Board(fen)
    lastmove, arrows = None, []
    if move_uci:
        mv = chess.Move.from_uci(move_uci)
        lastmove = mv
        arrows = [chess.svg.Arrow(mv.from_square, mv.to_square, color=arrow_color)]
    return chess.svg.board(board, size=size, lastmove=lastmove, arrows=arrows, orientation=not flipped,
                           coordinates=True, colors=BOARD_COLORS)
