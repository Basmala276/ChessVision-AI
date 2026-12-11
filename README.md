# ♞ ChessVision AI

**From Real-World Chessboards to Intelligent Move Analysis.**

ChessVision AI turns a photograph of a physical chessboard into a validated chess position and move
analysis. It is the web application version of our Kaggle notebook project (Computer Vision + Deep
Learning), using **the trained weights from that notebook unchanged**:

| Weight file | What it is | Classes / output |
|---|---|---|
| `models/corners_best.pt` | YOLO11s board-corner detector | `0:a8, 1:h8, 2:h1, 3:a1` |
| `models/pieces_best.pt`  | YOLO11s chess-piece detector  | `0:P 1:R 2:N 3:B 4:Q 5:K 6:p 7:r 8:n 9:b 10:q 11:k` |
| `models/move_policy.pt`  | residual CNN policy network (state_dict) | 18×8×8 input → 4,096 moves (from·64+to) |

Stockfish is an **external open-source engine** (not trained in this project) used for strategic analysis.

- **Backend**: FastAPI (all inference, models loaded once at start-up)
- **Frontend**: Streamlit (talks to the backend over HTTP only)

---

## 1. What happens when you click *Analyze Chessboard*

1. The photo is decoded in memory (no temporary files).
2. **Corners**: the corner YOLO model detects the 4 outer corners; the best box per class gives a8, h8, h1, a1.
   If exactly one is missing it is completed as a parallelogram (notebook rule).
3. **Pieces**: the piece YOLO model detects every piece (confidence ≥ 0.35, imgsz 1024).
4. **Homography**: `cv2.getPerspectiveTransform` maps the corners to an 8×8 board plane.
5. **Square mapping**: each piece's *base* (bottom-centre of its box, raised by `BASE_FRAC = 0.05` of the
   box height) is projected onto the board; if two pieces land on one square the more confident wins.
6. **8×8 matrix → FEN → python-chess validation.**
7. **Visualisations**: detections, warped board, labelled warped board, digital SVG board.
8. **CNN**: top-3 most likely *human* moves (legal moves only, real softmax probabilities).
9. **Stockfish**: top-3 strongest moves (multipv 3, 0.3 s, evaluation from White's point of view).

If the position is not legal, the recognition results are shown but **no moves are suggested**.

### Faithfulness to the notebook

- `backend/utils/chess_pipeline.py` is the notebook's `chess_pipeline.py` (cell 7) **byte-for-byte unchanged**.
- The inference settings are the ones the executed notebook chose (see `backend/config.py`):
  `BASE_FRAC=0.05`, `PIECE_CONF=0.35`, corner `conf=0.05`, `imgsz=1024`, `USE_CORNER_REFINE=False`,
  `USE_ORIENTATION_FIX=False`, Stockfish `0.3 s`, `multipv=3`.
  Note: `chess_pipeline.BoardRecognizer` has a default `base_frac=0.15`; the notebook passes `BASE_FRAC=0.05`
  everywhere, and so does the app.
- The CNN is loaded with `chess_pipeline.MovePredictor` (build_policy_net(64, 6) + `load_state_dict`).
  The tests check that it reproduces the notebook's printed output exactly
  (`Qd1 69.5%, Bb2 5.8%, Qe1 4.4%` for the notebook's demo position).

**Additions (no change to the inference logic):**

| Addition | Why |
|---|---|
| `assign_detections()` in `vision_service.py` | Reports, for each YOLO box, the square it was mapped to, or why it was dropped. It uses the same anchor, homography, margin and "most confident wins" rule as `cp.boxes_to_matrix`, and every request checks that both give the same matrix. This is how the labelled board shows the *actual* confidence of the detection behind each square (the notebook's cell 42 did this by re-running `boxes_to_matrix` per box; the result is the same). |
| FEN metadata overrides | Optional castling / en passant / counters; the default is exactly `cp.matrix_to_fen`. |
| Stockfish guards | No analysis for game-over positions; the engine restarts once if it crashed. |
| Move-detection confidence rule | `cp.detect_move` always returns the closest move. The app reports it only if it explains the change with ≤ 2 unexplained squares (`exact` / `probable`); otherwise the status is `undetermined` and no move is reported. |

---

## 2. Project structure

```text
chessvision-ai/
├── backend/
│   ├── main.py                 FastAPI app + endpoints
│   ├── config.py               settings (env / .env), notebook defaults
│   ├── schemas.py              Pydantic models
│   ├── services/
│   │   ├── model_loader.py     loads YOLO ×2, CNN, Stockfish once
│   │   ├── vision_service.py   corners → pieces → homography → squares → FEN
│   │   ├── move_prediction.py  CNN top-3 human moves
│   │   ├── stockfish_service.py
│   │   └── move_detection.py   move between two photos
│   ├── utils/
│   │   ├── chess_pipeline.py   ← the notebook's module, unchanged
│   │   ├── visualization.py    A/C/D visualisations
│   │   └── image_utils.py      upload validation, base64 encoding
│   ├── data/notebook_metrics.json   metrics transcribed from the notebook outputs
│   └── assets/fonts/           DejaVu fonts (free licence) for readable labels
├── frontend/
│   ├── app.py                  Streamlit entry point + navigation
│   ├── views/                  home, analysis, move_detection, performance, about
│   └── components/             api client, UI styling, chess widgets
├── models/                     the three .pt files
├── samples/
│   ├── dataset_test/           held-out ChessReD2K test photos (created by the script)
│   ├── external/               your own generalisation photos (+ README)
│   └── manifest.json
├── scripts/prepare_samples.py
├── tests/
├── .streamlit/config.toml      dark navy / gold theme
├── results.json                from the notebook (cell 41)
├── requirements.txt  .env.example  .gitignore
├── run_windows.bat  run_linux.sh
└── README.md
```

---

## 3. Setup on Windows (VS Code)

**Python**: 3.11 or 3.12 recommended (3.10–3.13 work). Install from python.org and tick *Add to PATH*.

```bat
cd path\to\chessvision-ai
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code: *Ctrl+Shift+P → Python: Select Interpreter →* `.venv`.

### GPU (optional)

Everything runs on CPU (≈1–3 s per photo). For an NVIDIA GPU, install the CUDA build of PyTorch
**before** `pip install -r requirements.txt` (pick the command for your CUDA version at
https://pytorch.org/get-started/locally/), for example:

```bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

`CHESSVISION_DEVICE=auto` (default) uses CUDA when `torch.cuda.is_available()`, otherwise CPU.
Force one with `CHESSVISION_DEVICE=cpu` or `cuda` in `.env`. The active device is shown in the
sidebar and at `GET /models/status`.

### Model weights

Put the three files in `models/` (already there in the delivered ZIP):

```
models/corners_best.pt   models/pieces_best.pt   models/move_policy.pt
```

Other locations: set `CORNER_WEIGHTS`, `PIECE_WEIGHTS`, `POLICY_WEIGHTS` or `CHESSVISION_MODELS_DIR` in `.env`.

### Stockfish

| OS | Install | Path |
|---|---|---|
| Windows | Download from https://stockfishchess.org/download/ and unzip, e.g. to `C:\stockfish\` | `STOCKFISH_PATH=C:\stockfish\stockfish-windows-x86-64-avx2.exe` |
| macOS | `brew install stockfish` | found automatically (`/opt/homebrew/bin/stockfish`) |
| Linux | `sudo apt install stockfish` | found automatically (`/usr/games/stockfish`) |

Copy `.env.example` to `.env` and set `STOCKFISH_PATH` if it is not on your PATH. Without Stockfish
the app still works; the Stockfish section shows these instructions instead.

---

## 4. Run

**One click (Windows):** double-click `run_windows.bat` (opens a backend and a frontend window).
**Linux/macOS:** `./run_linux.sh`.

**Manually, two terminals** (from the project root, venv activated):

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
streamlit run frontend/app.py
```

- App: http://localhost:8501
- API docs (Swagger): http://127.0.0.1:8000/docs

---

## 5. Sample images

The app can show a gallery of **real photos from the held-out test games** (ChessReD2K test split:
games 0, 33, 76, never used for training). The photos are not bundled; the script below fetches
only the selected files (not the full dataset) once:

```bash
python scripts/prepare_samples.py
```

It picks, per test game, a starting/opening, a middlegame and an endgame photo (the three test games
were shot from different camera set-ups) plus two consecutive pairs for Move Detection. It
writes the ground-truth FEN of every photo (from `annotations.json`, same code as the notebook) to
`samples/manifest.json`. Sources and image IDs are listed there and in the gallery.

- **Kaggle login**: if KaggleHub asks for credentials, create a token at https://www.kaggle.com/settings
  (*API → Create New Token*), save `kaggle.json` to `C:\Users\<you>\.kaggle\` (Linux/macOS `~/.kaggle/`),
  or set `KAGGLE_USERNAME` / `KAGGLE_KEY`.
- **Already downloaded the dataset?** `python scripts/prepare_samples.py --dataset-root D:\data\chessboard-corner-detect`
- **Smaller files**: `--max-side 2048`.
- **External photos** (other boards / your own): see `samples/external/README.md`, then
  `python scripts/prepare_samples.py --external-only`. They are kept as a separate group.

---

## 6. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + which models are ready |
| GET | `/models/status` | per-model load status, device, versions, inference settings |
| POST | `/analyze` | multipart: `file`, `side_to_move` (`w`/`b`), optional `castling` (`auto`), `en_passant`, `halfmove`, `fullmove`, `piece_conf`, `base_frac`, `use_orientation_fix`, `stockfish_time`, `include_images`, `show_box_labels` |
| POST | `/moves` | JSON `{"fen": ...}`: CNN + Stockfish for a FEN (used when you change side to move) |
| POST | `/detect-move` | multipart: `before`, `after`, `turn` (`auto`/`w`/`b`) |
| GET | `/samples`, `/samples/{id}` | gallery list / image file |
| GET | `/metrics` | `results.json` + metrics transcribed from the notebook |

**Images in responses** are returned inline as **data URIs**: `images.detections` (JPEG), `images.warped`
(JPEG), `images.labeled` (PNG), and `images.board_svg` (SVG markup). Decode with
`base64.b64decode(uri.split(",", 1)[1])`. Use `include_images=false` for JSON only.

Errors: `400` empty file · `413` too large (> 20 MB) · `415` not an image / unsupported type ·
`422` undecodable image, no chessboard found, or bad form values · `503` model files missing.

```bash
curl -F "file=@board.jpg" -F "side_to_move=w" http://127.0.0.1:8000/analyze
```

---

## 7. Model performance (from the notebook)

| Metric (ChessReD2K test games, 306 photos) | Value |
|---|---|
| Square accuracy (full pipeline) | 99.95 % |
| Complete-board accuracy | 98.37 % |
| Boards with ≤ 1 error | 99.35 % |
| Valid FEN | 99.67 % |
| Corner error | 0.15 % of board side; orientation correct 100 % |
| Piece detection | mAP50 0.999, mAP50-95 0.904 |
| CNN top-1 / top-3 (held-out games) | 34.77 % / 60.34 % (MLP baseline 21.07 % / 39.93 %) |
| Move detection (302 pairs) | 100 % side known, 99.7 % side unknown |

These are **dataset test** results (same board and piece set as training). Real-world
generalisation was not measured in the notebook.

---

## 8. Tests

```bash
python -m pytest -q
```

| Test file | Covers |
|---|---|
| `test_models.py` | all three weights load; YOLO class mappings; CNN checkpoint = architecture (strict); CNN reproduces the notebook output on CPU; CNN moves are legal |
| `test_pipeline.py` | `assign_detections` ≡ `boxes_to_matrix`; orientation rotation; FEN defaults; invalid FEN detection; move detection exact/probable/undetermined/no-change; corner completion |
| `test_api.py` | health/status; full `/analyze` run; confidences come from real detections; invalid/empty/corrupt/oversized files; image without a board; bad form values; `/moves` legality; invalid and game-over positions; `/detect-move`; `/metrics`; `/samples`; missing model files (503); missing Stockfish |
| `test_prepare_samples.py` | sample selection logic on a synthetic annotations file |
| `test_samples.py` | **accuracy vs ground truth on the real held-out photos**; skipped until `prepare_samples.py` has been run |

The `/analyze` smoke tests use two low-resolution crops cut from the notebook's own output figure
(`tests/fixtures/`, explained in the README there). They prove that the pipeline runs end to end; they
are not accuracy tests.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| *Cannot reach the backend* in the app | Start `uvicorn backend.main:app --host 127.0.0.1 --port 8000` first; wait for `backend ready` in its log. Check `CHESSVISION_BACKEND_URL`. |
| `Weight file not found` / HTTP 503 | Put the `.pt` files in `models/` (exact names) or set the paths in `.env`. See `GET /models/status`. |
| `No chessboard found` (422) | The whole board **including its outer border** must be visible; at most one corner may be hidden. Avoid extreme angles and heavy glare. |
| Position marked invalid | A piece was missed or confused (e.g. pawn on rank 1/8, missing king). Retake from a slightly higher angle, or lower *Piece confidence threshold* in Advanced settings. Moves are deliberately withheld for illegal positions. |
| Wrong side / moves look odd | The photo cannot show whose turn it is. Pick the correct *Side to move*, or use *Re-evaluate moves*. |
| Stockfish unavailable | Install it (section 3) and set `STOCKFISH_PATH` to the **.exe file**, not the folder. Restart the backend. |
| `ModuleNotFoundError: backend` / `frontend` | Run commands from the project root folder (where this README is). |
| `chess` errors such as `STATUS_...` missing | Use `chess==1.11.2` (as pinned). python-chess 2.x renamed the validation statuses. |
| Torch installs but CUDA is not used | Install the CUDA build of torch (section 3); check `GET /models/status` → `cuda_available`. |
| iPhone HEIC photos rejected (415) | Export/convert to JPEG first. |
| Port already in use | `uvicorn ... --port 8001` and set `CHESSVISION_BACKEND_URL=http://127.0.0.1:8001`. |
| KaggleHub 401/403 | Add your Kaggle API token (section 5) and accept the dataset's terms on its Kaggle page. |
| Slow first request | The first YOLO call warms up the model (~1–2 s on CPU). Later requests are faster. |

---

## 10. Credits

- Dataset: **ChessReD** — A. Masouris & J. van Gemert, *End-to-End Chess Recognition* (2023); Kaggle
  copy `franciscoana/chessboard-corner-detect`. Games for the move model: `datasnaek/chess` (Lichess).
- Move-model idea and MLP baseline adapted from the FestinBiju *Chess-Move-Prediction-Model* repository.
- Ultralytics YOLO11, OpenCV, PyTorch, python-chess, Stockfish, FastAPI, Streamlit.
- DejaVu fonts: see `backend/assets/fonts/DejaVu-LICENSE.txt`.
