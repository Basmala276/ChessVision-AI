"""FastAPI endpoint tests (real models, CPU)."""
import io

import chess
import numpy as np
import pytest
from PIL import Image

from backend.config import Settings
from backend.services.model_loader import ModelRegistry


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_status(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["vision_ready"] and h["policy_ready"]
    s = client.get("/models/status").json()
    keys = {m["key"]: m for m in s["models"]}
    assert keys["corners"]["loaded"] and keys["pieces"]["loaded"] and keys["policy"]["loaded"]
    assert s["inference_settings"]["base_frac"] == 0.05 and s["inference_settings"]["piece_conf"] == 0.35


def test_analyze_end_to_end(client, board_png):
    r = client.post("/analyze", files={"file": ("board.png", board_png, "image/png")}, data={"side_to_move": "w"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["corners"]) == 4
    assert j["fen"]["fen"].split()[1] == "w"
    # every confidence shown for a square is the confidence of an actual detection
    det_conf = {(d["final_square"], d["piece_symbol"]): d["confidence"] for d in j["detections"] if d["status"] == "assigned"}
    for p in j["pieces"]:
        assert det_conf[(p["square"], p["piece_symbol"])] == p["confidence"]
    assert j["fen"]["piece_counts"]["total"] == len(j["pieces"])
    for k in ("detections", "warped", "labeled"):
        assert j["images"][k].startswith("data:image/")
    assert j["images"]["board_svg"].lstrip().startswith("<svg")
    if not j["fen"]["valid"]:          # this degraded crop is not recognised perfectly
        assert j["cnn"]["moves"] == [] and j["stockfish"]["moves"] == []
        assert j["fen"]["problem_messages"]


def test_analyze_black_to_move(client, board_png):
    r = client.post("/analyze", files={"file": ("b.png", board_png)}, data={"side_to_move": "b", "include_images": "false"})
    assert r.status_code == 200 and r.json()["fen"]["side_to_move"] == "b"
    assert r.json()["images"]["labeled"] is None


@pytest.mark.parametrize("payload,name,code", [
    (b"", "empty.jpg", 400),
    (b"hello, I am not an image", "note.txt", 415),
    (b"hello, I am not an image", "fake.jpg", 415),
    (b"\xff\xd8\xff\xe0broken-jpeg", "broken.jpg", 422),
])
def test_invalid_uploads(client, payload, name, code):
    r = client.post("/analyze", files={"file": (name, payload)}, data={"side_to_move": "w"})
    assert r.status_code == code, r.text


def test_image_without_chessboard(client):
    rng = np.random.default_rng(1)
    for arr in (np.full((480, 640, 3), 128, np.uint8), rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)):
        r = client.post("/analyze", files={"file": ("x.png", _png(arr))}, data={"side_to_move": "w"})
        assert r.status_code == 422 and "chessboard" in r.json()["detail"].lower()


def test_file_too_large(client, monkeypatch):
    from backend.main import settings
    monkeypatch.setattr(settings, "max_upload_mb", 0.001)
    r = client.post("/analyze", files={"file": ("big.png", _png(np.zeros((200, 200, 3), np.uint8)) + b"0" * 5000)})
    assert r.status_code == 413


def test_bad_form_values(client, board_png):
    assert client.post("/analyze", files={"file": ("b.png", board_png)}, data={"side_to_move": "x"}).status_code == 422
    assert client.post("/analyze", files={"file": ("b.png", board_png)}, data={"castling": "XYZ"}).status_code == 422
    assert client.post("/analyze", files={"file": ("b.png", board_png)}, data={"en_passant": "z9"}).status_code == 422


def test_moves_endpoint_legal_and_consistent(client):
    fen = "r5k1/1p2bppp/p3b3/P7/BP6/B1q1P3/6PP/1Q3RK1 w - - 0 1"
    j = client.post("/moves", json={"fen": fen}).json()
    b = chess.Board(fen)
    assert [m["san"] for m in j["cnn"]["moves"]] == ["Qd1", "Bb2", "Qe1"]
    for m in j["cnn"]["moves"] + j["stockfish"]["moves"]:
        assert chess.Move.from_uci(m["uci"]) in b.legal_moves and m["legal"]
    if j["stockfish"]["available"]:
        assert len(j["stockfish"]["moves"]) == 3
        assert j["comparison"]["available"]


def test_moves_invalid_and_game_over(client):
    assert client.post("/moves", json={"fen": "nonsense"}).status_code == 422
    j = client.post("/moves", json={"fen": "8/8/8/8/8/8/8/K7 w - - 0 1"}).json()   # no black king
    assert not j["fen"]["valid"] and j["cnn"]["moves"] == [] and j["stockfish"]["moves"] == []
    mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"   # fool's mate
    j = client.post("/moves", json={"fen": mate}).json()
    assert j["fen"]["valid"] and j["fen"]["is_game_over"] and j["cnn"]["moves"] == []


def test_detect_move_same_photo_is_no_change(client, board_png):
    r = client.post("/detect-move", files={"before": ("a.png", board_png), "after": ("b.png", board_png)},
                    data={"turn": "auto", "include_images": "false"})
    assert r.status_code == 200 and r.json()["status"] == "no_change" and r.json()["move"] is None


def test_metrics_match_results_json(client):
    m = client.get("/metrics").json()
    full = m["results_json"]["recognition_test"]["(B) full pipeline"]
    assert full["square accuracy %"] == 99.95 and full["board match %"] == 98.37
    assert m["results_json"]["policy_test"]["our CNN policy"]["top-1 %"] == 34.77


def test_samples_endpoint(client):
    j = client.get("/samples").json()
    assert "samples" in j
    for s in j["samples"]:
        assert client.get(f"/samples/{s['id']}").status_code == 200
    assert client.get("/samples/..%2F..%2Fbackend%2Fmain").status_code == 404


def test_missing_model_files(client, tmp_path, board_png):
    reg = ModelRegistry(Settings(models_dir=tmp_path, stockfish_path=str(tmp_path / "no_stockfish")))
    reg.load_all()
    assert not reg.vision_ready and not reg.policy_ready and not reg.stockfish_ready
    assert "not found" in reg.states["corners"].error
    real = client.app.state.registry
    client.app.state.registry = reg
    try:
        assert client.get("/health").json()["status"] == "degraded"
        r = client.post("/analyze", files={"file": ("b.png", board_png)})
        assert r.status_code == 503
        j = client.post("/moves", json={"fen": chess.STARTING_FEN}).json()
        assert not j["cnn"]["available"] and not j["stockfish"]["available"] and j["stockfish"]["install_help"]
    finally:
        client.app.state.registry = real


def test_missing_stockfish_keeps_cnn_working(client):
    reg = client.app.state.registry
    sf, state = reg.stockfish, reg.states["stockfish"]
    reg.stockfish = None
    reg.states["stockfish"] = type(state)(name=state.name, path=None, error="Stockfish executable not found")
    try:
        j = client.post("/moves", json={"fen": chess.STARTING_FEN}).json()
        assert len(j["cnn"]["moves"]) == 3 and not j["stockfish"]["available"]
        assert "not found" in j["stockfish"]["message"] and not j["comparison"]["available"]
    finally:
        reg.stockfish, reg.states["stockfish"] = sf, state
