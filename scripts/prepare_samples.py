"""
Prepare the sample gallery from the ORIGINAL dataset used by the notebook.

    python scripts/prepare_samples.py                      # download only the selected files via KaggleHub
    python scripts/prepare_samples.py --dataset-root PATH  # use a local copy of the dataset instead

Only the held-out ChessReD2K TEST split (games 0, 33, 76: never used for training) is sampled.
The script downloads `annotations.json` and then ONLY the selected photos (not the full dataset),
copies them to samples/dataset_test/, computes the ground-truth FEN of each photo from the
annotations (same code as the notebook), and writes samples/manifest.json, which the backend
serves at GET /samples. It runs once; the application never downloads anything at start-up.

KaggleHub authentication: public datasets usually download without login; if Kaggle asks for
credentials, create an API token at https://www.kaggle.com/settings and either put kaggle.json in
~/.kaggle/ (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json) or set KAGGLE_USERNAME / KAGGLE_KEY.

External photos: put your own (or other legally reusable) photos in samples/external/ and describe
them in samples/external/sources.json (see samples/external/README.md); they are added to the
manifest as a separate "external" group, never mixed with the dataset test images.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.utils import chess_pipeline as cp  # noqa: E402

HANDLE = "franciscoana/chessboard-corner-detect"
SAMPLES = ROOT / "samples"
DATASET_DIR = SAMPLES / "dataset_test"
EXTERNAL_DIR = SAMPLES / "external"
CITATION = ("ChessReD (Masouris & van Gemert, 2023), Kaggle copy franciscoana/chessboard-corner-detect; "
            "ChessReD2K official test split")


# --------------------------------------------------------------------------------------
# annotations helpers (same logic as notebook cells 11, 12 and 28)
# --------------------------------------------------------------------------------------
def index_annotations(ann: dict):
    images = {im["id"]: im for im in ann["images"]}
    pieces = defaultdict(list)
    for p in ann["annotations"]["pieces"]:
        pieces[p["image_id"]].append(p)
    corners = {c["image_id"]: c["corners"] for c in ann["annotations"]["corners"]}
    test_ids = [i for i in ann["splits"]["chessred2k"]["test"]["image_ids"] if i in corners]
    return images, pieces, test_ids


def gt_matrix(pieces_of_img: list[dict]):
    M = cp.empty_matrix()
    for p in pieces_of_img:
        if p["category_id"] in cp.CHESSRED_ID_TO_SYMBOL:
            r, c = cp.square_to_rc(p["chessboard_position"])
            M[r][c] = cp.CHESSRED_ID_TO_SYMBOL[p["category_id"]]
    return M


def turn_of(im: dict) -> str:  # ChessReD: photo k is taken after k half-moves
    return "w" if im["move_id"] % 2 == 0 else "b"


def n_pieces(M) -> int:
    return sum(v != cp.EMPTY for row in M for v in row)


def category(im: dict, n: int) -> str:
    if im["move_id"] == 0:
        return "starting position"
    if n <= 14:
        return "endgame"
    if n >= 29:
        return "opening"
    return "middlegame"


def select(images, pieces, test_ids, per_game: int = 3, n_pairs: int = 2):
    """Pick a varied set from the test split: per game a start/opening, a middlegame and an endgame
    photo (different camera angles come from the different games), plus consecutive pairs."""
    by_game = defaultdict(list)
    for i in test_ids:
        by_game[images[i]["game_id"]].append(i)
    chosen, pairs = [], []
    for g in sorted(by_game):
        ids = sorted(by_game[g], key=lambda i: images[i]["move_id"])
        info = [(i, n_pieces(gt_matrix(pieces[i]))) for i in ids]
        picks = []
        for want in ("starting position", "opening", "middlegame", "endgame"):
            cands = [i for i, n in info if category(images[i], n) == want and i not in picks]
            if cands:
                picks.append(cands[len(cands) // 2] if want != "starting position" else cands[0])
        # keep start (or opening), one middlegame, one endgame
        keep = []
        for want in (("starting position", "opening"), ("middlegame",), ("endgame",)):
            for i in picks:
                if category(images[i], n_pieces(gt_matrix(pieces[i]))) in want and i not in keep:
                    keep.append(i)
                    break
        chosen += keep[:per_game]
        if len(pairs) < n_pairs:
            mids = [i for i, n in info if category(images[i], n) == "middlegame"]
            for a in mids[len(mids) // 3:]:
                nxt = [b for b in ids if images[b]["move_id"] == images[a]["move_id"] + 1]
                if not nxt:
                    continue
                b = nxt[0]
                truth = cp.true_move_between(gt_matrix(pieces[a]), gt_matrix(pieces[b]), turn_of(images[a]))
                if truth:
                    pairs.append((a, b, truth))
                    break
    return chosen, pairs


# --------------------------------------------------------------------------------------
def fetch(rel_path: str, dataset_root: Path | None) -> Path:
    if dataset_root:
        p = dataset_root / rel_path
        if p.exists():
            return p
        hits = list(dataset_root.rglob(Path(rel_path).name))
        if hits:
            return hits[0]
        raise FileNotFoundError(f"{rel_path} not found under {dataset_root}")
    import kagglehub

    return Path(kagglehub.dataset_download(HANDLE, path=rel_path))


def entry_for(im: dict, M, folder: str = "dataset_test") -> dict:
    n = n_pieces(M)
    t = turn_of(im)
    return {
        "id": Path(im["file_name"]).stem,
        "file": im["file_name"],
        "folder": folder,
        "title": f"Game {im['game_id']} · move {im['move_id']}",
        "source": CITATION,
        "image_id": im["id"], "game_id": im["game_id"], "move_id": im["move_id"], "split": "chessred2k/test",
        "category": category(im, n),
        "side_to_move": t,
        "ground_truth_fen": cp.matrix_to_fen(M, t),
        "n_pieces": n,
        "license": "see the dataset pages on Kaggle and 4TU.ResearchData (original ChessReD release: CC BY 4.0)",
    }


def external_entries() -> list[dict]:
    src = EXTERNAL_DIR / "sources.json"
    if not src.exists():
        return []
    out = []
    for s in json.loads(src.read_text(encoding="utf-8")):
        if not (EXTERNAL_DIR / s["file"]).exists():
            print(f"  ! external file missing, skipped: {s['file']}")
            continue
        out.append({"id": "ext_" + Path(s["file"]).stem, "file": s["file"], "folder": "external",
                    "title": s.get("title", Path(s["file"]).stem), "source": s.get("source", "external photo"),
                    "category": s.get("category", "external (generalisation test)"),
                    "side_to_move": s.get("side_to_move"), "ground_truth_fen": s.get("ground_truth_fen"),
                    "license": s.get("license"), "split": "external"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path, help="local copy of the dataset (folder with annotations.json)")
    ap.add_argument("--per-game", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=2, help="consecutive photo pairs for Move Detection")
    ap.add_argument("--max-side", type=int, default=0, help="downscale copies to this size (0 = keep original)")
    ap.add_argument("--external-only", action="store_true", help="only re-register samples/external/")
    args = ap.parse_args(argv)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SAMPLES / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    if args.external_only:
        samples = [s for s in old.get("samples", []) if s["folder"] == "dataset_test"] + external_entries()
        manifest_path.write_text(json.dumps({**old, "samples": samples}, indent=2), encoding="utf-8")
        print(f"manifest updated: {len(samples)} samples")
        return 0

    print("1/3 reading annotations.json ...")
    ann_path = fetch("annotations.json", args.dataset_root)
    ann = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    images, pieces, test_ids = index_annotations(ann)
    print(f"    test split: {len(test_ids)} images, games {sorted({images[i]['game_id'] for i in test_ids})}")

    chosen, pairs = select(images, pieces, test_ids, args.per_game, args.pairs)
    needed = list(dict.fromkeys(chosen + [i for a, b, _ in pairs for i in (a, b)]))
    print(f"2/3 copying {len(needed)} test photos ...")
    entries = []
    for i in needed:
        im = images[i]
        src = fetch(im["path"], args.dataset_root)
        dst = DATASET_DIR / im["file_name"]
        if args.max_side:
            import cv2

            img = cv2.imread(str(src))
            s = args.max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        else:
            shutil.copy(src, dst)
        e = entry_for(im, gt_matrix(pieces[i]))
        entries.append(e)
        print(f"    {e['file']:<22} {e['category']:<18} {e['ground_truth_fen']}")

    move_pairs = [{"before": Path(images[a]["file_name"]).stem, "after": Path(images[b]["file_name"]).stem,
                   "title": f"Game {images[a]['game_id']}: move {images[a]['move_id']} → {images[b]['move_id']}",
                   "ground_truth_move": f"{t['san']} ({t['move']})", "turn": t["turn"]} for a, b, t in pairs]
    manifest = {"dataset": HANDLE, "citation": CITATION, "split": "ChessReD2K test (games 0, 33, 76)",
                "note": "All dataset_test images come from the held-out test games; none were used for training.",
                "samples": entries + external_entries(), "move_pairs": move_pairs}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"3/3 wrote {manifest_path} ({len(manifest['samples'])} samples, {len(move_pairs)} move pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
