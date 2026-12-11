"""The three trained weight files load and behave like in the notebook."""
import pytest
import torch

from backend.utils import chess_pipeline as cp
from tests.conftest import MODELS

NOTEBOOK_FEN = "r5k1/1p2bppp/p3b3/P7/BP6/B1q1P3/6PP/1Q3RK1 w - - 0 1"   # notebook cell 40


@pytest.mark.parametrize("name,expected", [
    ("corners_best.pt", {0: "a8", 1: "h8", 2: "h1", 3: "a1"}),
    ("pieces_best.pt", cp.YOLO_PIECE_NAMES),
])
def test_yolo_weights_and_class_mapping(name, expected):
    from ultralytics import YOLO
    m = YOLO(str(MODELS / name))
    assert m.task == "detect"
    assert {int(k): v for k, v in m.names.items()} == expected


def test_policy_checkpoint_matches_architecture():
    sd = torch.load(MODELS / "move_policy.pt", map_location="cpu")
    net = cp.build_policy_net()
    res = net.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    assert sum(p.numel() for p in net.parameters()) == 8_849_184
    out = net.eval()(torch.zeros(1, cp.N_PLANES, 8, 8))
    assert out.shape == (1, 4096)


def test_policy_reproduces_notebook_output_on_cpu():
    """Notebook cell 40 printed: Our model : [('Qd1', 0.695), ('Bb2', 0.058), ('Qe1', 0.044)]"""
    mp = cp.MovePredictor(str(MODELS / "move_policy.pt"), device="cpu")
    top = mp.top_moves(NOTEBOOK_FEN, k=3)
    assert [m["san"] for m in top] == ["Qd1", "Bb2", "Qe1"]
    assert [round(m["prob"], 3) for m in top] == [0.695, 0.058, 0.044]


def test_policy_moves_are_legal():
    import chess
    mp = cp.MovePredictor(str(MODELS / "move_policy.pt"), device="cpu")
    for fen in [chess.STARTING_FEN, NOTEBOOK_FEN, "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1",
                "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "8/P7/8/8/8/8/k7/7K w - - 0 1"]:
        b = chess.Board(fen)
        for m in mp.top_moves(fen, k=3):
            assert chess.Move.from_uci(m["move"]) in b.legal_moves
