"""
chess_pipeline.py  --  shared code for the Chess Vision + Move Prediction project.

Pipeline:
    image --(1) corner detector-> 4 board corners (a8, h8, h1, a1)
          --(2) piece detector--> boxes + classes
          --(3) homography -----> 8x8 board -> FEN (validated with python-chess)
          --(4) move prediction-> Stockfish best moves + our ML policy model
                                  + move detection from two consecutive images

Board coordinate convention used everywhere (matches ChessReD labels):
    corner "top_left"     = outer corner next to a8
    corner "top_right"    = outer corner next to h8
    corner "bottom_right" = outer corner next to h1
    corner "bottom_left"  = outer corner next to a1
    board matrix[row][col]: row 0 = rank 8 ... row 7 = rank 1, col 0 = file a ... col 7 = file h
"""
from __future__ import annotations

import numpy as np
import chess

# --------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------
# ChessReD category ids -> FEN symbols (12 = empty)
CHESSRED_ID_TO_SYMBOL = {
    0: "P", 1: "R", 2: "N", 3: "B", 4: "Q", 5: "K",
    6: "p", 7: "r", 8: "n", 9: "b", 10: "q", 11: "k",
}
# YOLO class index for the piece detector (we keep the ChessReD ids 0..11)
YOLO_PIECE_NAMES = {i: s for i, s in CHESSRED_ID_TO_SYMBOL.items()}
CORNER_NAMES = ["top_left", "top_right", "bottom_right", "bottom_left"]   # = a8, h8, h1, a1
CORNER_CLASS_NAMES = {0: "a8", 1: "h8", 2: "h1", 3: "a1"}
FILES = "abcdefgh"
EMPTY = "empty"


def square_to_rc(square: str) -> tuple[int, int]:
    """'a8' -> (0, 0), 'h1' -> (7, 7)."""
    return 8 - int(square[1]), FILES.index(square[0])


def rc_to_square(r: int, c: int) -> str:
    return f"{FILES[c]}{8 - r}"


def empty_matrix() -> list[list[str]]:
    return [[EMPTY] * 8 for _ in range(8)]


# --------------------------------------------------------------------------------------
# Geometry (stage 1)
# --------------------------------------------------------------------------------------
def corners_from_detections(boxes_xyxy, classes, scores):
    """Stage 1 model = YOLO detector with 4 classes (0=a8, 1=h8, 2=h1, 3=a1 corner), one small box
    per corner. Returns (4,2) corners in the order a8, h8, h1, a1, or None.
    If exactly one corner is missing it is completed as a parallelogram from the other three."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    classes = np.asarray(classes).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    pts = [None] * 4
    for k in range(4):
        sel = np.where(classes == k)[0]
        if len(sel):
            b = boxes[sel[np.argmax(scores[sel])]]
            pts[k] = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    missing = [k for k in range(4) if pts[k] is None]
    if len(missing) > 1:
        return None
    if missing:
        k = missing[0]
        pts[k] = pts[(k + 1) % 4] + pts[(k + 3) % 4] - pts[(k + 2) % 4]
    return np.array(pts, dtype=np.float32)


def board_homography(corners: np.ndarray, size: float = 8.0) -> np.ndarray:
    """Homography image -> board plane where a8 corner=(0,0), h1 corner=(size,size).
    corners: (4,2) in order top_left(a8), top_right(h8), bottom_right(h1), bottom_left(a1)."""
    import cv2
    src = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def warp_board(img: np.ndarray, corners: np.ndarray, out: int = 800) -> np.ndarray:
    """Top-down 800x800 view of the board (a8 top-left, h1 bottom-right)."""
    import cv2
    H = board_homography(corners, size=out)
    return cv2.warpPerspective(img, H, (out, out))


def extract_64_squares(img: np.ndarray, corners: np.ndarray, out: int = 800,
                       pad: float = 0.12, size: int = 64) -> list[np.ndarray]:
    """Original team contract for stage 1: 64 square crops (64x64x3), a8..h8, a7..h7, ..., a1..h1.
    Extra padding at the top so tall pieces are not cut."""
    import cv2
    warped = warp_board(img, corners, out)
    s = out / 8
    p = int(round(s * pad))
    crops = []
    for r in range(8):
        for c in range(8):
            y0 = max(int(r * s) - 2 * p, 0)
            y1 = min(int((r + 1) * s) + p // 2, out)
            x0 = max(int(c * s) - p, 0)
            x1 = min(int((c + 1) * s) + p, out)
            crops.append(cv2.resize(warped[y0:y1, x0:x1], (size, size)))
    return crops


def to_board_plane(points_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Project image points (N,2) to the board plane (units = squares)."""
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return hom[:, :2] / hom[:, 2:3]


def piece_anchor(box_xyxy: np.ndarray, base_frac: float) -> np.ndarray:
    """Point that represents where the piece touches the board: bottom-centre of the box,
    moved up by base_frac * box height (tuned in notebook 01 on ground-truth labels)."""
    b = np.asarray(box_xyxy, dtype=np.float64).reshape(-1, 4)
    cx = (b[:, 0] + b[:, 2]) / 2
    y = b[:, 3] - base_frac * (b[:, 3] - b[:, 1])
    return np.stack([cx, y], axis=1)


def boxes_to_matrix(boxes_xyxy, symbols, scores, H, base_frac: float = 0.15,
                    margin: float = 0.25) -> list[list[str]]:
    """Stage 3a: assign each detected piece to a square. If two pieces land on the same
    square keep the most confident one. Boxes that land outside the board are dropped."""
    M = empty_matrix()
    best = {}
    if len(boxes_xyxy) == 0:
        return M
    pts = to_board_plane(piece_anchor(np.asarray(boxes_xyxy), base_frac), H)
    for (x, y), sym, sc in zip(pts, symbols, scores):
        if not (-margin <= x < 8 + margin and -margin <= y < 8 + margin):
            continue
        c, r = int(np.clip(np.floor(x), 0, 7)), int(np.clip(np.floor(y), 0, 7))
        if (r, c) not in best or sc > best[(r, c)][1]:
            best[(r, c)] = (sym, sc)
    for (r, c), (sym, _) in best.items():
        M[r][c] = sym
    return M


# --------------------------------------------------------------------------------------
# FEN (stage 3)
# --------------------------------------------------------------------------------------
def matrix_to_placement(M) -> str:
    rows = []
    for r in range(8):
        s, run = "", 0
        for c in range(8):
            v = M[r][c]
            if v == EMPTY or v is None:
                run += 1
            else:
                if run:
                    s += str(run)
                    run = 0
                s += v
        if run:
            s += str(run)
        rows.append(s)
    return "/".join(rows)


def placement_to_matrix(placement: str) -> list[list[str]]:
    M = empty_matrix()
    board = chess.Board(placement.split()[0] + " w - - 0 1")
    for sq, pc in board.piece_map().items():
        M[7 - chess.square_rank(sq)][chess.square_file(sq)] = pc.symbol()
    return M


def infer_castling(M) -> str:
    """Castling rights are not visible in a photo. Grant a right only when king and rook
    still stand on their original squares (the most likely situation)."""
    rights = ""
    if M[7][4] == "K":
        if M[7][7] == "R":
            rights += "K"
        if M[7][0] == "R":
            rights += "Q"
    if M[0][4] == "k":
        if M[0][7] == "r":
            rights += "k"
        if M[0][0] == "r":
            rights += "q"
    return rights or "-"


def matrix_to_fen(M, turn: str = "w") -> str:
    return f"{matrix_to_placement(M)} {turn} {infer_castling(M)} - 0 1"


def validate_fen(fen: str) -> tuple[bool, list[str]]:
    """Returns (is_valid, list of problems) using python-chess."""
    board = chess.Board(fen)
    status = board.status()
    if status == chess.STATUS_VALID:
        return True, []
    names = [n for n in dir(chess) if n.startswith("STATUS_") and n != "STATUS_VALID"]
    problems = [n[7:].lower() for n in names if status & getattr(chess, n)]
    return False, problems


def matrix_to_board(M, turn: str = "w") -> chess.Board:
    return chess.Board(matrix_to_fen(M, turn))


def square_accuracy(M_pred, M_true) -> float:
    return float(np.mean([M_pred[r][c] == M_true[r][c] for r in range(8) for c in range(8)]))


def matrix_errors(M_pred, M_true) -> int:
    return sum(M_pred[r][c] != M_true[r][c] for r in range(8) for c in range(8))


def rotate_matrix(M, k: int):
    """Rotate the 8x8 matrix by k*90 degrees counter-clockwise."""
    return np.rot90(np.array(M, dtype=object), k).tolist()


def orientation_score(M) -> float:
    """How plausible is it that M is seen from White's side (rank 1 at the bottom)?
    Pawns can never stand on rank 1 or 8; white pieces usually stay in the lower half
    and black pieces in the upper half."""
    s = 0.0
    for r in range(8):
        rank = 8 - r
        for c in range(8):
            v = M[r][c]
            if v == EMPTY:
                continue
            if v in "Pp" and rank in (1, 8):
                s -= 5
            if v.isupper():
                s += (4.5 - rank) / 3.5
            else:
                s += (rank - 4.5) / 3.5
    return s


def best_orientation(M) -> int:
    """k (0..3) such that rotate_matrix(M, k) is the most plausible orientation."""
    return int(np.argmax([orientation_score(rotate_matrix(M, k)) for k in range(4)]))


# --------------------------------------------------------------------------------------
# Move detection from two boards (stage 4c)
# --------------------------------------------------------------------------------------
def detect_move(M_before, M_after, turn: str | None = None):
    """Find the legal move that best explains the change between two recognised boards.
    Robust to recognition noise: picks the legal move whose result differs from M_after in
    the fewest squares. turn: 'w', 'b' or None (try both sides).
    Returns dict(move=uci, san=..., turn=..., mismatches=int) or None."""
    best = None
    for t in ([turn] if turn else ["w", "b"]):
        b = matrix_to_board(M_before, t)
        for mv in list(b.legal_moves if b.is_valid() else b.pseudo_legal_moves):
            b2 = b.copy(stack=False)
            try:
                san = b2.san(mv)
            except Exception:
                san = mv.uci()
            b2.push(mv)
            d = matrix_errors(placement_to_matrix(b2.board_fen()), M_after)
            if best is None or d < best["mismatches"]:
                best = {"move": mv.uci(), "san": san, "turn": t, "mismatches": d}
    return best


def true_move_between(M_before, M_after, turn: str):
    """Ground-truth move between two ground-truth boards (exact match required)."""
    r = detect_move(M_before, M_after, turn)
    return r if r and r["mismatches"] == 0 else None


# --------------------------------------------------------------------------------------
# Stockfish (stage 4a)
# --------------------------------------------------------------------------------------
def find_stockfish() -> str | None:
    import shutil, os
    for p in [shutil.which("stockfish"), "/usr/games/stockfish", "/usr/bin/stockfish"]:
        if p and os.path.exists(p):
            return p
    return None


class StockfishAdvisor:
    def __init__(self, path: str | None = None, threads: int = 2, hash_mb: int = 128):
        import chess.engine
        path = path or find_stockfish()
        if path is None:
            raise FileNotFoundError("Stockfish not found. On Kaggle run: !apt-get -qq install -y stockfish")
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.engine.configure({"Threads": threads, "Hash": hash_mb})

    def top_moves(self, fen: str, n: int = 3, seconds: float = 0.3):
        import chess.engine
        board = chess.Board(fen)
        infos = self.engine.analyse(board, chess.engine.Limit(time=seconds), multipv=n)
        out = []
        for info in infos:
            mv = info["pv"][0]
            score = info["score"].white()
            out.append({
                "move": mv.uci(), "san": board.san(mv),
                "score_cp_white": score.score(mate_score=100000),
                "mate": score.mate(),
            })
        return out

    def close(self):
        self.engine.quit()


# --------------------------------------------------------------------------------------
# ML move model (stage 4b)
# --------------------------------------------------------------------------------------
N_PLANES = 18  # 12 piece planes + side to move + 4 castling + en-passant


def encode_board(board: chess.Board) -> np.ndarray:
    """(18, 8, 8) uint8. Always from the side-to-move's perspective is NOT used: we keep the
    absolute board and give the side to move as a plane (simple and easy to explain)."""
    x = np.zeros((N_PLANES, 8, 8), dtype=np.uint8)
    for sq, pc in board.piece_map().items():
        idx = (pc.piece_type - 1) + (0 if pc.color == chess.WHITE else 6)
        x[idx, 7 - chess.square_rank(sq), chess.square_file(sq)] = 1
    if board.turn == chess.WHITE:
        x[12, :, :] = 1
    x[13, :, :] = board.has_kingside_castling_rights(chess.WHITE)
    x[14, :, :] = board.has_queenside_castling_rights(chess.WHITE)
    x[15, :, :] = board.has_kingside_castling_rights(chess.BLACK)
    x[16, :, :] = board.has_queenside_castling_rights(chess.BLACK)
    if board.ep_square is not None:
        x[17, 7 - chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1
    return x


def move_to_index(mv: chess.Move) -> int:
    """from*64 + to (promotions are folded into the same index; we promote to queen)."""
    return mv.from_square * 64 + mv.to_square


def index_to_move(board: chess.Board, idx: int) -> chess.Move:
    f, t = divmod(int(idx), 64)
    mv = chess.Move(f, t)
    if board.piece_type_at(f) == chess.PAWN and chess.square_rank(t) in (0, 7):
        mv = chess.Move(f, t, promotion=chess.QUEEN)
    return mv


def legal_mask(board: chess.Board) -> np.ndarray:
    m = np.zeros(4096, dtype=bool)
    for mv in board.legal_moves:
        m[move_to_index(mv)] = True
    return m


def build_policy_net(channels: int = 64, blocks: int = 6):
    import torch.nn as nn

    class Res(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.b1 = nn.BatchNorm2d(ch)
            self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm2d(ch)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            y = self.act(self.b1(self.c1(x)))
            y = self.b2(self.c2(y))
            return self.act(x + y)

    class PolicyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
            self.body = nn.Sequential(*[Res(channels) for _ in range(blocks)])
            self.head = nn.Sequential(nn.Conv2d(channels, 32, 1), nn.ReLU(inplace=True),
                                      nn.Flatten(), nn.Linear(32 * 64, 4096))

        def forward(self, x):
            return self.head(self.body(self.stem(x)))

    return PolicyNet()


class MovePredictor:
    """Wraps the trained policy network: FEN -> top-k legal moves with probabilities."""

    def __init__(self, weights_path: str, device: str | None = None, channels=64, blocks=6):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = build_policy_net(channels, blocks).to(self.device)
        self.net.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.net.eval()

    def top_moves(self, fen: str, k: int = 3):
        torch = self.torch
        board = chess.Board(fen)
        x = torch.from_numpy(encode_board(board)[None].astype(np.float32)).to(self.device)
        with torch.no_grad():
            logits = self.net(x)[0].cpu().numpy()
        mask = legal_mask(board)
        if not mask.any():
            return []
        logits[~mask] = -1e9
        p = np.exp(logits - logits.max())
        p /= p.sum()
        order = np.argsort(-p)[:k]
        out = []
        for i in order:
            if not mask[i]:
                break
            mv = index_to_move(board, i)
            out.append({"move": mv.uci(), "san": board.san(mv), "prob": float(p[i])})
        return out


# --------------------------------------------------------------------------------------
# Full recogniser (stages 1-3)
# --------------------------------------------------------------------------------------
class BoardRecognizer:
    def __init__(self, corner_weights: str, piece_weights: str, base_frac: float = 0.15,
                 corner_imgsz: int = 1024, piece_imgsz: int = 1024, piece_conf: float = 0.35):
        from ultralytics import YOLO
        self.corner_model = YOLO(corner_weights)
        self.piece_model = YOLO(piece_weights)
        self.base_frac = base_frac
        self.corner_imgsz, self.piece_imgsz, self.piece_conf = corner_imgsz, piece_imgsz, piece_conf

    def detect_corners(self, img):
        r = self.corner_model.predict(img, imgsz=self.corner_imgsz, conf=0.05, verbose=False, max_det=20)[0]
        return corners_from_detections(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                       r.boxes.conf.cpu().numpy())  # (4,2) a8,h8,h1,a1

    def detect_pieces(self, img):
        r = self.piece_model.predict(img, imgsz=self.piece_imgsz, conf=self.piece_conf,
                                     verbose=False, max_det=64)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        symbols = [YOLO_PIECE_NAMES[c] for c in cls]
        return boxes, symbols, conf

    def recognize(self, img, turn: str = "w", corners=None):
        """img: BGR numpy array or path. Returns dict with matrix, fen, validity, corners, pieces."""
        import cv2
        if isinstance(img, str):
            img = cv2.imread(img)
        if corners is None:
            corners = self.detect_corners(img)
        if corners is None:
            return {"ok": False, "error": "board not found"}
        H = board_homography(corners)
        boxes, symbols, conf = self.detect_pieces(img)
        M = boxes_to_matrix(boxes, symbols, conf, H, self.base_frac)
        fen = matrix_to_fen(M, turn)
        valid, problems = validate_fen(fen)
        return {"ok": True, "matrix": M, "fen": fen, "valid": valid, "problems": problems,
                "corners": corners, "boxes": boxes, "symbols": symbols, "conf": conf}


def show_board(fen_or_board, size: int = 300, lastmove: str | None = None):
    """Returns an SVG object that Jupyter displays as a 2D board."""
    import chess.svg
    from IPython.display import SVG
    b = chess.Board(fen_or_board) if isinstance(fen_or_board, str) else fen_or_board
    lm = chess.Move.from_uci(lastmove) if lastmove else None
    return SVG(chess.svg.board(b, size=size, lastmove=lm))
