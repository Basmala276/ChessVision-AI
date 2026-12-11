"""Accuracy check on the real held-out test photos (installed by scripts/prepare_samples.py).
Skipped automatically when no samples are installed."""
import json
from pathlib import Path

import chess
import pytest

from tests.conftest import ROOT

MANIFEST = ROOT / "samples" / "manifest.json"


def _samples():
    if not MANIFEST.exists():
        return []
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [s for s in m.get("samples", []) if s["folder"] == "dataset_test"
            and (ROOT / "samples" / s["folder"] / s["file"]).exists()]


SAMPLES = _samples()


@pytest.mark.skipif(not SAMPLES, reason="no dataset samples installed (run scripts/prepare_samples.py)")
@pytest.mark.parametrize("sample", SAMPLES, ids=[s["id"] for s in SAMPLES])
def test_sample_matches_ground_truth(client, sample):
    data = (ROOT / "samples" / sample["folder"] / sample["file"]).read_bytes()
    r = client.post("/analyze", files={"file": (sample["file"], data)},
                    data={"side_to_move": sample["side_to_move"], "include_images": "false"})
    assert r.status_code == 200, r.text
    j = r.json()
    print(sample["id"], "pred", j["fen"]["placement"], "gt", sample["ground_truth_fen"].split()[0])
    gt = chess.Board(sample["ground_truth_fen"])
    pred = chess.Board(j["fen"]["fen"])
    wrong = sum(gt.piece_at(sq) != pred.piece_at(sq) for sq in chess.SQUARES)
    assert wrong <= 1, f"{wrong} squares differ"          # notebook: 99.35% of test boards have <= 1 error
    if j["fen"]["valid"]:
        b = chess.Board(j["fen"]["fen"])
        for m in j["cnn"]["moves"] + j["stockfish"]["moves"]:
            assert chess.Move.from_uci(m["uci"]) in b.legal_moves
