"""
Stage 4a: Stockfish strategic analysis (external engine, not a model trained in this project).

Same call as the notebook's `StockfishAdvisor.top_moves`: `engine.analyse(board, Limit(time=seconds),
multipv=n)`, scores taken from White's point of view (`score.white()`), mate scores mapped with
mate_score=100000. A few guards were added (game-over positions, an engine that crashed).
"""
from __future__ import annotations

import logging
import platform

import chess
import chess.engine

from backend.services.model_loader import ModelRegistry
from backend.services.move_prediction import describe_move

log = logging.getLogger("chessvision.stockfish")

INSTALL_HELP = {
    "windows": "Download the Windows build from https://stockfishchess.org/download/, unzip it (e.g. to "
               "C:\\stockfish\\) and set STOCKFISH_PATH=C:\\stockfish\\stockfish-windows-x86-64-avx2.exe in .env.",
    "linux": "sudo apt install stockfish   (binary at /usr/games/stockfish), or set STOCKFISH_PATH.",
    "macos": "brew install stockfish   (binary at /opt/homebrew/bin/stockfish), or set STOCKFISH_PATH.",
}


def current_os() -> str:
    s = platform.system().lower()
    return "windows" if s.startswith("win") else "macos" if s == "darwin" else "linux"


def analyse(registry: ModelRegistry, fen: str, n: int = 3, seconds: float = 0.3) -> list[dict]:
    board = chess.Board(fen)
    if board.is_game_over():
        return []
    for attempt in (1, 2):
        try:
            with registry.stockfish_lock:
                infos = registry.stockfish.engine.analyse(board, chess.engine.Limit(time=seconds), multipv=n)
            break
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, BrokenPipeError) as e:
            log.warning("Stockfish failed (%s); restarting (attempt %d)", e, attempt)
            registry.restart_stockfish()
            if registry.stockfish is None or attempt == 2:
                raise
    if isinstance(infos, dict):
        infos = [infos]
    out = []
    for rank, info in enumerate(infos, 1):
        if not info.get("pv"):
            continue
        mv = info["pv"][0]
        score = info["score"].white()
        cp_white = score.score(mate_score=100000)
        mate = score.mate()
        d = describe_move(board, mv.uci())
        d.update({
            "rank": rank,
            "score_cp_white": cp_white,
            "score_pawns_white": None if mate is not None else round(cp_white / 100.0, 2),
            "mate": mate,
            "depth": info.get("depth"),
            "pv_san": _pv_san(board, info["pv"][:6]),
        })
        out.append(d)
    return out


def _pv_san(board: chess.Board, pv) -> list[str]:
    b = board.copy(stack=False)
    sans = []
    for m in pv:
        try:
            sans.append(b.san(m))
            b.push(m)
        except Exception:
            break
    return sans


def format_eval(d: dict) -> str:
    if d.get("mate") is not None:
        m = d["mate"]
        return f"Mate in {abs(m)} for {'White' if m > 0 else 'Black'}"
    p = d["score_pawns_white"]
    return f"{p:+.2f}"
