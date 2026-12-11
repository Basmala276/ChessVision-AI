"""Selection logic of scripts/prepare_samples.py on a small synthetic annotations.json
(real ChessReD structure, generated positions). No download involved."""
import chess

from scripts import prepare_samples as ps

SYM2CAT = {v: k for k, v in ps.cp.CHESSRED_ID_TO_SYMBOL.items()}
GAME = ("e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7 c4 c6 cxb5 axb5 Nc3 Bb7 "
        "Bg5 b4 Nb1 h6 Bh4 c5 dxe5 Nxe4 Bxe7 Qxe7 exd6 Qf6 Nbd2 Nxd6 Nc4 Nxc4 Bxc4 Nb6 Ne5 Rae8 Bxf7+ Rxf7 "
        "Nxf7 Rxe1+ Qxe1 Kxf7 Qe3 Qg5 Qxg5 hxg5 b3 Ke6 a3 Kd6 axb4 cxb4 Ra5 Nd5 f3 Bc8 Kf2 Bf5 Ra7 g6 Ra6+ Kc5 "
        "Ke1 Nf4 g3 Nxh3 Kd2 Kb5 Rd6 Kc5 Ra6 Nf2 g4 Bd3 Re6").split()


def _fake_annotations(games=(0, 33, 76)):
    images, pieces, corners, test_ids = [], [], [], []
    iid = 0
    for g in games:
        b = chess.Board()
        for k in range(len(GAME) + 1):
            name = f"G{g:03d}_IMG{k:03d}.jpg"
            images.append({"id": iid, "file_name": name, "path": f"images/{g}/{name}", "game_id": g, "move_id": k,
                           "width": 3024, "height": 3024})
            for sq, pc in b.piece_map().items():
                pieces.append({"image_id": iid, "category_id": SYM2CAT[pc.symbol()],
                               "chessboard_position": chess.square_name(sq)})
            corners.append({"image_id": iid, "corners": {}})
            test_ids.append(iid)
            iid += 1
            if k < len(GAME):
                b.push_san(GAME[k])
    return {"images": images, "annotations": {"pieces": pieces, "corners": corners},
            "splits": {"chessred2k": {"test": {"image_ids": test_ids}}}}


def test_selection_covers_phases_and_finds_true_pairs():
    images, pieces, test_ids = ps.index_annotations(_fake_annotations())
    chosen, pairs = ps.select(images, pieces, test_ids, per_game=3, n_pairs=2)
    cats = {ps.category(images[i], ps.n_pieces(ps.gt_matrix(pieces[i]))) for i in chosen}
    assert {"starting position", "middlegame", "endgame"} <= cats
    assert len(chosen) == 9 and len({images[i]["game_id"] for i in chosen}) == 3
    assert len(pairs) == 2
    for a, b, truth in pairs:
        assert images[b]["move_id"] == images[a]["move_id"] + 1
        assert truth["mismatches"] == 0
    e = ps.entry_for(images[chosen[0]], ps.gt_matrix(pieces[chosen[0]]))
    assert e["ground_truth_fen"] == chess.STARTING_FEN and e["split"] == "chessred2k/test"
