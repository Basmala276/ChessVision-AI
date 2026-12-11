"""Pure-logic tests: square mapping, FEN, validation, orientation, move detection."""
import chess
import numpy as np

from backend.services import move_detection, vision_service
from backend.utils import chess_pipeline as cp


def test_assign_detections_matches_boxes_to_matrix():
    rng = np.random.default_rng(0)
    H = cp.board_homography(np.array([[100, 100], [900, 120], [950, 900], [80, 880]], np.float32))
    for _ in range(50):
        n = rng.integers(0, 40)
        x0 = rng.uniform(0, 1000, n)
        y0 = rng.uniform(0, 1000, n)
        boxes = np.stack([x0, y0, x0 + rng.uniform(10, 80, n), y0 + rng.uniform(20, 150, n)], 1)
        syms = list(rng.choice(list("PRNBQKprnbqk"), n))
        conf = rng.uniform(0.35, 1, n)
        M = cp.boxes_to_matrix(boxes, syms, conf, H, 0.05)
        dets = vision_service.assign_detections(boxes, syms, conf, H, 0.05)
        M2 = cp.empty_matrix()
        for d in dets:
            if d["status"] == "assigned":
                r, c = cp.square_to_rc(d["square"])
                M2[r][c] = d["symbol"]
        assert M == M2
        # the kept detection is the most confident one on its square
        for d in dets:
            if d["status"] == "duplicate_suppressed":
                kept = [e for e in dets if e["status"] == "assigned" and e["square"] == d["square"]][0]
                assert kept["conf"] >= d["conf"]


def test_rotate_rc_matches_rotate_matrix():
    M = [[f"{r}{c}" for c in range(8)] for r in range(8)]
    for k in range(4):
        R = cp.rotate_matrix(M, k)
        for r in range(8):
            for c in range(8):
                r2, c2 = vision_service.rotate_rc(r, c, k)
                assert R[r2][c2] == M[r][c]


def test_build_fen_default_equals_notebook():
    M = cp.placement_to_matrix(chess.STARTING_BOARD_FEN)
    assert vision_service.build_fen(M, "w") == cp.matrix_to_fen(M, "w") == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert vision_service.build_fen(M, "b", "-", "-", 3, 12).endswith(" b - - 3 12")


def test_invalid_positions_are_flagged():
    ok, probs = vision_service.validate_fen_safe("8/8/8/8/8/8/8/8 w - - 0 1")
    assert not ok and "no_white_king" in probs
    ok, probs = vision_service.validate_fen_safe("4k3/8/8/8/8/8/8/P3K3 w - - 0 1")
    assert not ok and "pawns_on_backrank" in probs
    ok, probs = vision_service.validate_fen_safe("this is not a fen")
    assert not ok
    assert vision_service.validate_fen_safe(chess.STARTING_FEN) == (True, [])


def test_move_detection_exact_probable_undetermined_and_no_change():
    b = chess.Board()
    before = cp.placement_to_matrix(b.board_fen())
    b.push_san("e4")
    after = cp.placement_to_matrix(b.board_fen())
    r = move_detection.detect(before, after, "w")
    assert r["status"] == "exact" and r["move"]["uci"] == "e2e4" and r["move"]["legal"]
    r = move_detection.detect(before, after, None)          # side unknown
    assert r["status"] == "exact" and r["move"]["uci"] == "e2e4"
    noisy = [row[:] for row in after]
    noisy[0][0] = cp.EMPTY                                   # one recognition error
    assert move_detection.detect(before, noisy, "w")["status"] == "probable"
    garbage = cp.placement_to_matrix("8/8/8/8/8/8/8/4K2k")
    r = move_detection.detect(before, garbage, "w")
    assert r["status"] == "undetermined" and r["move"] is None
    assert move_detection.detect(before, before, "w")["status"] == "no_change"


def test_corner_completion_from_three():
    boxes = np.array([[0, 0, 10, 10], [90, 0, 100, 10], [90, 90, 100, 100]], float)  # a8, h8, h1 ; a1 missing
    c = cp.corners_from_detections(boxes, [0, 1, 2], [0.9, 0.9, 0.9])
    assert np.allclose(c[3], [5, 95])
    assert cp.corners_from_detections(boxes[:2], [0, 1], [0.9, 0.9]) is None
