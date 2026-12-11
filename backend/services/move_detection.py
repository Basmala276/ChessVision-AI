"""
Stage 4c: which move was played between two photos (notebook cells 37-38).

`chess_pipeline.detect_move(M_before, M_after, turn)` is used unchanged: it tries every legal move
of the 'before' position (pseudo-legal moves if that position is not valid) and keeps the one whose
resulting board differs from the recognised 'after' board in the fewest squares.

The notebook always returns the closest move. For the application we add a confidence rule so we
never present a guess as a detection:
    mismatches == 0                         -> "exact"      (the move explains the change perfectly)
    0 < mismatches <= MOVE_MAX_MISMATCHES   -> "probable"   (explained up to recognition noise)
    otherwise                               -> "undetermined" (no move is reported)
and identical boards -> "no_change".
"""
from __future__ import annotations

import chess

from backend.services.move_prediction import describe_move
from backend.utils import chess_pipeline as cp


def changed_squares(M_before, M_after) -> list[dict]:
    out = []
    for r in range(8):
        for c in range(8):
            if M_before[r][c] != M_after[r][c]:
                out.append({"square": cp.rc_to_square(r, c),
                            "before": None if M_before[r][c] == cp.EMPTY else M_before[r][c],
                            "after": None if M_after[r][c] == cp.EMPTY else M_after[r][c]})
    return out


def detect(M_before, M_after, turn: str | None, max_mismatches: int = 2) -> dict:
    diff = changed_squares(M_before, M_after)
    result = {"status": "undetermined", "changed_squares": diff, "move": None, "closest_candidate": None,
              "message": ""}
    if not diff:
        result.update(status="no_change", message="Both photos show the same position: no move was played "
                                                  "(or the move was not visible to the recogniser).")
        return result
    best = cp.detect_move(M_before, M_after, turn)
    if best is None:
        result["message"] = "No legal or pseudo-legal move exists in the 'before' position."
        return result
    before_board = cp.matrix_to_board(M_before, best["turn"])
    mv = chess.Move.from_uci(best["move"])
    legal = before_board.is_valid() and mv in before_board.legal_moves
    try:
        info = describe_move(before_board, best["move"])
    except Exception:  # e.g. 'before' board without a king: SAN cannot be computed reliably
        info = {"uci": best["move"], "san": best["san"], "from_square": best["move"][:2],
                "to_square": best["move"][2:4]}
    info.update({"turn": best["turn"], "mismatches": int(best["mismatches"]), "legal": bool(legal),
                 "before_position_valid": bool(before_board.is_valid())})
    if best["mismatches"] == 0:
        result.update(status="exact", move=info,
                      message="The move explains every changed square exactly.")
    elif best["mismatches"] <= max_mismatches:
        result.update(status="probable", move=info,
                      message=f"The move explains the change except for {best['mismatches']} square(s), "
                              "most likely recognition noise. Please double-check.")
    else:
        result.update(status="undetermined", closest_candidate=info,
                      message=f"No single legal move explains the change (best candidate still differs in "
                              f"{best['mismatches']} squares). The photos may be more than one move apart, "
                              "show different boards, or contain recognition errors, so no move is reported.")
    return result
