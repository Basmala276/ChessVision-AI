"""
Stages 1-3 of the notebook pipeline: corners -> pieces -> homography -> 8x8 matrix -> FEN.

The functions below are the notebook's own inference code (cells 24, 28, 40 and 42),
moved out of the notebook so they no longer depend on global variables:

    predict_corners()   = notebook `_corners_once` + `predict_corners` (refine pass optional, off by default)
    predict_pieces()    = notebook `predict_pieces`
    recognize()         = notebook `run_pipeline` stages 1-3, using `cp.boxes_to_matrix` with BASE_FRAC

The only addition is `assign_detections()`, which reports, for every YOLO box, which square
`cp.boxes_to_matrix` gave it (or why it was dropped). It uses the very same anchor point,
homography, margin and "most confident box wins" rule, and its result is checked against
`cp.boxes_to_matrix` on every call, so the confidence shown for a square is always the
confidence of the detection that actually produced that square in the FEN.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import chess
import numpy as np

from backend.config import Settings
from backend.services.model_loader import ModelRegistry
from backend.utils import chess_pipeline as cp

log = logging.getLogger("chessvision.vision")

PIECE_NAMES = {"p": "Pawn", "r": "Rook", "n": "Knight", "b": "Bishop", "q": "Queen", "k": "King"}
UNICODE = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
           "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}


class BoardNotFoundError(Exception):
    """The corner detector found fewer than 3 of the 4 corners."""


def symbol_color(sym: str) -> str:
    return "White" if sym.isupper() else "Black"


def symbol_name(sym: str) -> str:
    return PIECE_NAMES[sym.lower()]


# --------------------------------------------------------------------------------------
# Stage 1: corners (notebook cell 24)
# --------------------------------------------------------------------------------------
def _yolo_device(registry: ModelRegistry):
    return 0 if registry.device.startswith("cuda") else "cpu"


def _corners_once(registry: ModelRegistry, img: np.ndarray, s: Settings):
    r = registry.corner_model.predict(img, imgsz=s.corner_imgsz, conf=s.corner_conf, verbose=False,
                                      max_det=s.corner_max_det, device=_yolo_device(registry))[0]
    boxes = r.boxes.xyxy.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy()
    conf = r.boxes.conf.cpu().numpy()
    corners = cp.corners_from_detections(boxes, cls, conf)
    # per-corner confidence = confidence of the box corners_from_detections picked for that class
    info = []
    for k in range(4):
        sel = np.where(cls.astype(int) == k)[0]
        if len(sel):
            info.append({"conf": float(conf[sel[np.argmax(conf[sel])]]), "estimated": False})
        else:
            info.append({"conf": None, "estimated": True})
    return corners, info


def predict_corners(registry: ModelRegistry, img: np.ndarray, s: Settings, refine: bool | None = None):
    """corners (4,2) in the order a8, h8, h1, a1 (image pixels) or None, plus per-corner info."""
    refine = s.use_corner_refine if refine is None else refine
    pc, info = _corners_once(registry, img, s)
    if pc is None or not refine:
        return pc, info
    h, w = img.shape[:2]
    x0, y0 = pc.min(0)
    x1, y1 = pc.max(0)
    m = 0.15 * max(x1 - x0, y1 - y0)
    x0, y0 = int(max(x0 - m, 0)), int(max(y0 - m, 0))
    x1, y1 = int(min(x1 + m, w)), int(min(y1 + m, h))
    pc2, info2 = _corners_once(registry, np.ascontiguousarray(img[y0:y1, x0:x1]), s)
    if pc2 is None:
        return pc, info
    return pc2 + np.array([x0, y0], dtype=np.float32), info2


# --------------------------------------------------------------------------------------
# Stage 2: pieces (notebook cell 28)
# --------------------------------------------------------------------------------------
def predict_pieces(registry: ModelRegistry, img: np.ndarray, s: Settings, conf: float | None = None):
    r = registry.piece_model.predict(img, imgsz=s.piece_imgsz, conf=s.piece_conf if conf is None else conf,
                                     verbose=False, max_det=s.piece_max_det, device=_yolo_device(registry))[0]
    return (r.boxes.xyxy.cpu().numpy(), [cp.YOLO_PIECE_NAMES[int(c)] for c in r.boxes.cls.cpu().numpy()],
            r.boxes.conf.cpu().numpy())


# --------------------------------------------------------------------------------------
# Stage 3: square assignment (same rule as cp.boxes_to_matrix)
# --------------------------------------------------------------------------------------
def assign_detections(boxes, symbols, scores, H, base_frac: float, margin: float = 0.25) -> list[dict]:
    """For each detection: board-plane anchor (x, y in squares), assigned square or reason it was dropped."""
    out = []
    if len(boxes) == 0:
        return out
    anchors_img = cp.piece_anchor(np.asarray(boxes), base_frac)
    pts = cp.to_board_plane(anchors_img, H)
    best: dict[tuple[int, int], int] = {}
    for j, ((x, y), sym, sc) in enumerate(zip(pts, symbols, scores)):
        d = {"index": j, "symbol": sym, "conf": float(sc), "box": [float(v) for v in boxes[j]],
             "anchor_img": [float(anchors_img[j][0]), float(anchors_img[j][1])],
             "anchor_board": [float(x), float(y)], "square": None, "status": "off_board"}
        out.append(d)
        if not (-margin <= x < 8 + margin and -margin <= y < 8 + margin):
            continue
        c, r = int(np.clip(np.floor(x), 0, 7)), int(np.clip(np.floor(y), 0, 7))
        d["square"] = cp.rc_to_square(r, c)
        d["rc"] = (r, c)
        if (r, c) not in best or sc > out[best[(r, c)]]["conf"]:
            best[(r, c)] = j
    kept = set(best.values())
    for d in out:
        if d["square"] is None:
            continue
        d["status"] = "assigned" if d["index"] in kept else "duplicate_suppressed"
    return out


def rotate_rc(r: int, c: int, k: int) -> tuple[int, int]:
    """Where cell (r, c) ends up after cp.rotate_matrix(M, k) (np.rot90, counter-clockwise)."""
    for _ in range(k % 4):
        r, c = 7 - c, r
    return r, c


# --------------------------------------------------------------------------------------
# FEN with optional metadata overrides
# --------------------------------------------------------------------------------------
def build_fen(M, turn: str = "w", castling: str = "auto", en_passant: str = "-",
              halfmove: int = 0, fullmove: int = 1) -> str:
    """Default (castling='auto', ep='-', 0, 1) == cp.matrix_to_fen(M, turn), the notebook's FEN."""
    if castling in (None, "", "auto"):
        castling = cp.infer_castling(M)
    castling = castling or "-"
    return f"{cp.matrix_to_placement(M)} {turn} {castling} {en_passant or '-'} {int(halfmove)} {int(fullmove)}"


def validate_fen_safe(fen: str) -> tuple[bool, list[str]]:
    try:
        return cp.validate_fen(fen)
    except ValueError as e:
        return False, [f"unparseable_fen: {e}"]


# --------------------------------------------------------------------------------------
@dataclass
class Recognition:
    corners: np.ndarray
    corner_info: list[dict]
    H: np.ndarray
    detections: list[dict]
    matrix: list[list[str]]
    orientation_k: int
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def squares(self) -> dict[str, dict[str, Any]]:
        """square -> the detection that occupies it in the final matrix."""
        return {d["final_square"]: d for d in self.detections if d["status"] == "assigned"}


def recognize(registry: ModelRegistry, img: np.ndarray, s: Settings, *, piece_conf: float | None = None,
              base_frac: float | None = None, use_orientation_fix: bool | None = None,
              use_corner_refine: bool | None = None) -> Recognition:
    base_frac = s.base_frac if base_frac is None else base_frac
    use_fix = s.use_orientation_fix if use_orientation_fix is None else use_orientation_fix
    timings = {}
    with registry.vision_lock:
        t0 = time.perf_counter()
        corners, corner_info = predict_corners(registry, img, s, refine=use_corner_refine)
        timings["corner_detection_ms"] = (time.perf_counter() - t0) * 1000
        if corners is None:
            raise BoardNotFoundError(
                "No chessboard found: the corner detector located fewer than 3 of the 4 board corners. "
                "Use a photo where the whole board (including its outer border) is visible.")
        t0 = time.perf_counter()
        boxes, syms, conf = predict_pieces(registry, img, s, conf=piece_conf)
        timings["piece_detection_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    H = cp.board_homography(corners)
    M = cp.boxes_to_matrix(boxes, syms, conf, H, base_frac, margin=s.board_margin)
    dets = assign_detections(boxes, syms, conf, H, base_frac, margin=s.board_margin)
    # consistency check against the notebook function
    M_check = cp.empty_matrix()
    for d in dets:
        if d["status"] == "assigned":
            r, c = d["rc"]
            M_check[r][c] = d["symbol"]
    if M_check != M:  # should never happen
        log.error("assign_detections disagrees with boxes_to_matrix")
        raise RuntimeError("internal square-mapping mismatch")

    k = 0
    if use_fix:
        k = cp.best_orientation(M)
        M = cp.rotate_matrix(M, k)
    for d in dets:
        d.pop("rc", None)
        if d["square"] is not None:
            r, c = cp.square_to_rc(d["square"])
            r2, c2 = rotate_rc(r, c, k)
            d["final_square"] = cp.rc_to_square(r2, c2)
        else:
            d["final_square"] = None
    timings["square_mapping_ms"] = (time.perf_counter() - t0) * 1000
    return Recognition(corners=corners, corner_info=corner_info, H=H, detections=dets, matrix=M,
                       orientation_k=k, timings=timings)


def piece_counts(M) -> dict[str, int]:
    w = sum(1 for row in M for v in row if v != cp.EMPTY and v.isupper())
    b = sum(1 for row in M for v in row if v != cp.EMPTY and v.islower())
    return {"total": w + b, "white": w, "black": b}


PROBLEM_TEXT = {
    "no_white_king": "No white king was recognised.",
    "no_black_king": "No black king was recognised.",
    "too_many_kings": "More than one king of the same colour was recognised.",
    "too_many_white_pawns": "More than 8 white pawns.",
    "too_many_black_pawns": "More than 8 black pawns.",
    "pawns_on_backrank": "A pawn stands on rank 1 or rank 8, which is impossible.",
    "too_many_white_pieces": "More than 16 white pieces.",
    "too_many_black_pieces": "More than 16 black pieces.",
    "bad_castling_rights": "The castling rights do not match the king and rook positions.",
    "invalid_ep_square": "The en passant square is not possible in this position.",
    "opposite_check": "The side that is NOT to move is in check (wrong side to move, or a recognition error).",
    "empty": "The board is empty.",
    "race_check": "Race-variant check (not applicable).",
    "race_over": "Race-variant over (not applicable).",
    "race_material": "Race-variant material (not applicable).",
    "too_many_checkers": "The king is attacked by too many pieces at once.",
    "impossible_check": "The check configuration cannot arise in a real game.",
    # names used by python-chess 2.x (the project pins 1.11.2, as in the notebook)
    "missing_king": "A king is missing.",
    "empty_board": "The board is empty.",
    "too_much_material": "Too many pieces for one side.",
}


def explain_problems(problems: list[str]) -> list[str]:
    return [PROBLEM_TEXT.get(p, p.replace("_", " ")) for p in problems]


def board_from_fen(fen: str) -> chess.Board:
    return chess.Board(fen)
