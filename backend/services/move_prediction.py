"""
Stage 4b: the trained CNN policy network (move_policy.pt).

Inference is `chess_pipeline.MovePredictor.top_moves` unchanged: the 18-plane encoding
(`encode_board`), the 4096 from*64+to output, illegal moves masked to -1e9, softmax over the
legal moves, promotions folded to a queen (`index_to_move`). The probabilities returned are the
model's softmax probabilities restricted to legal moves - NOT YOLO confidences and NOT accuracy.
"""
from __future__ import annotations

import chess

from backend.services.model_loader import ModelRegistry


def describe_move(board: chess.Board, uci: str) -> dict:
    mv = chess.Move.from_uci(uci)
    piece = board.piece_at(mv.from_square)
    captured = board.piece_at(mv.to_square)
    if board.is_en_passant(mv):
        captured = chess.Piece(chess.PAWN, not board.turn)
    after = board.copy(stack=False)
    after.push(mv)
    return {
        "uci": uci,
        "san": board.san(mv),
        "piece": chess.piece_name(piece.piece_type).title() if piece else None,
        "piece_symbol": piece.symbol() if piece else None,
        "color": ("White" if piece.color else "Black") if piece else None,
        "from_square": chess.square_name(mv.from_square),
        "to_square": chess.square_name(mv.to_square),
        "is_capture": board.is_capture(mv),
        "captured_piece": chess.piece_name(captured.piece_type).title() if captured else None,
        "is_check": after.is_check(),
        "is_checkmate": after.is_checkmate(),
        "promotion": chess.piece_name(mv.promotion).title() if mv.promotion else None,
        "is_castling": board.is_castling(mv),
        "legal": mv in board.legal_moves,
        "fen_after": after.fen(),
    }


def predict_human_moves(registry: ModelRegistry, fen: str, k: int = 3) -> list[dict]:
    board = chess.Board(fen)
    with registry.policy_lock:
        raw = registry.move_predictor.top_moves(fen, k=k)
    out = []
    for rank, m in enumerate(raw, 1):
        d = describe_move(board, m["move"])
        d.update({"rank": rank, "probability": float(m["prob"])})
        out.append(d)
    return out
