"""
ChessVision AI - FastAPI backend.

Start:   uvicorn backend.main:app --host 127.0.0.1 --port 8000
Docs:    http://127.0.0.1:8000/docs

All three trained models (and the Stockfish process) are loaded once, in the lifespan handler,
and shared by every request.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import chess
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from backend import schemas
from backend.config import settings
from backend.services import move_detection, move_prediction, stockfish_service, vision_service
from backend.services.model_loader import ModelRegistry
from backend.utils import chess_pipeline as cp
from backend.utils import visualization as viz
from backend.utils.image_utils import ImageValidationError, decode_image, encode_b64

__version__ = "1.0.0"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("chessvision.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = ModelRegistry(settings)
    await run_in_threadpool(registry.load_all)
    app.state.registry = registry
    log.info("ChessVision AI backend ready (vision=%s, policy=%s, stockfish=%s)",
             registry.vision_ready, registry.policy_ready, registry.stockfish_ready)
    yield
    registry.close()


app = FastAPI(
    title="ChessVision AI API",
    version=__version__,
    description="From real-world chessboards to intelligent move analysis. "
                "Corner YOLO + piece YOLO + homography -> FEN -> CNN human-move prediction + Stockfish.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(ImageValidationError)
async def _img_err(_: Request, exc: ImageValidationError):
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


@app.exception_handler(vision_service.BoardNotFoundError)
async def _board_err(_: Request, exc: vision_service.BoardNotFoundError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def _require_vision(reg: ModelRegistry):
    if not reg.vision_ready:
        errs = "; ".join(s.error for k, s in reg.states.items() if k in ("corners", "pieces") and s.error)
        raise HTTPException(503, f"Vision models are not loaded: {errs}")


def _parse_turn(v: str) -> str:
    v = (v or "w").strip().lower()
    if v in ("w", "white"):
        return "w"
    if v in ("b", "black"):
        return "b"
    raise HTTPException(422, "side_to_move must be 'w' (White) or 'b' (Black)")


async def _read_upload(f: UploadFile) -> bytes:
    data = await f.read(settings.max_upload_bytes + 1)
    await f.close()
    return data


# --------------------------------------------------------------------------------------
# helpers that build response parts
# --------------------------------------------------------------------------------------
def _fen_info(fen: str, M=None) -> schemas.FenInfo:
    valid, problems = vision_service.validate_fen_safe(fen)
    parts = fen.split()
    if M is None:
        try:
            M = cp.placement_to_matrix(parts[0])
        except Exception:
            M = cp.empty_matrix()
    info = dict(fen=fen, placement=parts[0], side_to_move=parts[1], castling=parts[2], en_passant=parts[3],
                halfmove=int(parts[4]), fullmove=int(parts[5]), valid=valid, problems=problems,
                problem_messages=vision_service.explain_problems(problems),
                piece_counts=schemas.PieceCounts(**vision_service.piece_counts(M)))
    if valid:
        b = chess.Board(fen)
        info["is_check"] = b.is_check()
        outcome = b.outcome()
        if outcome is not None:
            info["is_game_over"] = True
            info["game_over_reason"] = outcome.termination.name.replace("_", " ").title()
    return schemas.FenInfo(**info)


def _moves_for(reg: ModelRegistry, fen_info: schemas.FenInfo, sf_time: float):
    fen = fen_info.fen
    cnn = schemas.CNNResult(available=reg.policy_ready)
    sf = schemas.StockfishResult(available=reg.stockfish_ready, think_time_s=sf_time,
                                 install_help=stockfish_service.INSTALL_HELP)
    if reg.stockfish_ready:
        sf.engine = reg.states["stockfish"].details.get("engine")
    blocked = None
    if not fen_info.valid:
        blocked = ("The reconstructed position is not a legal chess position, so no moves are suggested "
                   "(they would be misleading). Fix: retake the photo, or correct the recognition.")
    elif fen_info.is_game_over:
        blocked = f"The game is over ({fen_info.game_over_reason}): there are no legal moves."
    if not reg.policy_ready:
        cnn.message = "CNN model not loaded: " + (reg.states.get("policy").error or "")
    elif blocked:
        cnn.message = blocked
    else:
        t0 = time.perf_counter()
        cnn.moves = [schemas.MoveOut(**m) for m in move_prediction.predict_human_moves(reg, fen, k=settings.policy_top_k)]
        cnn.elapsed_ms = (time.perf_counter() - t0) * 1000
    if not reg.stockfish_ready:
        sf.message = reg.states.get("stockfish").error if reg.states.get("stockfish") else "Stockfish not available"
    elif blocked:
        sf.message = blocked
    else:
        t0 = time.perf_counter()
        try:
            moves = stockfish_service.analyse(reg, fen, n=settings.stockfish_lines, seconds=sf_time)
            for m in moves:
                m["eval_text"] = stockfish_service.format_eval(m)
            sf.moves = [schemas.MoveOut(**m) for m in moves]
        except Exception as e:
            log.exception("Stockfish analysis failed")
            sf.available = False
            sf.message = f"Stockfish analysis failed: {e}"
        sf.elapsed_ms = (time.perf_counter() - t0) * 1000
    comp = schemas.Comparison(available=bool(cnn.moves and sf.moves))
    if comp.available:
        c, s = cnn.moves[0], sf.moves[0]
        comp.cnn_top, comp.stockfish_top = c, s
        comp.same_move = c.uci == s.uci
        comp.stockfish_best_in_cnn_top3 = s.uci in [m.uci for m in cnn.moves]
        comp.cnn_top_in_stockfish_top3 = c.uci in [m.uci for m in sf.moves]
        for m in sf.moves:
            if m.uci == c.uci:
                comp.cnn_top_eval_text = m.eval_text
    else:
        comp.message = blocked or "Both the CNN and Stockfish are needed for the comparison."
    return cnn, sf, comp


def _corners_out(rec: vision_service.Recognition) -> list[schemas.CornerOut]:
    return [schemas.CornerOut(name=n, x=float(x), y=float(y), confidence=info["conf"], estimated=info["estimated"])
            for n, (x, y), info in zip(["a8", "h8", "h1", "a1"], rec.corners, rec.corner_info)]


def _pieces_out(rec: vision_service.Recognition) -> list[schemas.PieceOut]:
    out = []
    for sq, d in sorted(rec.squares.items(), key=lambda kv: (-int(kv[0][1]), kv[0][0])):
        sym = d["symbol"]
        out.append(schemas.PieceOut(square=sq, piece_symbol=sym, piece=vision_service.symbol_name(sym),
                                    color=vision_service.symbol_color(sym), icon=vision_service.UNICODE[sym],
                                    confidence=d["conf"]))
    return out


def _detections_out(rec: vision_service.Recognition) -> list[schemas.DetectionOut]:
    return [schemas.DetectionOut(index=d["index"], piece_symbol=d["symbol"], piece=vision_service.symbol_name(d["symbol"]),
                                 color=vision_service.symbol_color(d["symbol"]), icon=vision_service.UNICODE[d["symbol"]],
                                 confidence=d["conf"], box=d["box"], anchor_image=d["anchor_img"],
                                 anchor_board=d["anchor_board"], square=d["square"], final_square=d["final_square"],
                                 status=d["status"]) for d in rec.detections]


# --------------------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------------------
@app.get("/health", response_model=schemas.HealthResponse, tags=["system"])
def health(request: Request):
    reg = _registry(request)
    ok = reg.vision_ready and reg.policy_ready
    return schemas.HealthResponse(status="ok" if ok else "degraded", version=__version__, device=reg.device,
                                  vision_ready=reg.vision_ready, policy_ready=reg.policy_ready,
                                  stockfish_ready=reg.stockfish_ready)


@app.get("/models/status", response_model=schemas.ModelsStatusResponse, tags=["system"])
def models_status(request: Request):
    reg = _registry(request)
    import torch
    try:
        import ultralytics
        uv = ultralytics.__version__
    except Exception:
        uv = None
    s = settings
    return schemas.ModelsStatusResponse(
        device=reg.device, cuda_available=torch.cuda.is_available(), torch_version=torch.__version__,
        ultralytics_version=uv, python_chess_version=chess.__version__,
        models=[schemas.ModelStatus(key=k, name=v.name, path=v.path, loaded=v.loaded, error=v.error,
                                    details=v.details, load_seconds=v.load_seconds) for k, v in reg.states.items()],
        inference_settings={"base_frac": s.base_frac, "corner_imgsz": s.corner_imgsz, "piece_imgsz": s.piece_imgsz,
                            "corner_conf": s.corner_conf, "piece_conf": s.piece_conf,
                            "use_corner_refine": s.use_corner_refine, "use_orientation_fix": s.use_orientation_fix,
                            "stockfish_time_s": s.stockfish_time, "max_upload_mb": s.max_upload_mb},
        stockfish_install_help=stockfish_service.INSTALL_HELP)


def _analyze_sync(reg: ModelRegistry, img, turn: str, castling: str, en_passant: str, halfmove: int, fullmove: int,
                  piece_conf: Optional[float], base_frac: Optional[float], use_orientation_fix: Optional[bool],
                  sf_time: float, include_images: bool, show_box_labels: bool) -> schemas.AnalyzeResponse:
    t_all = time.perf_counter()
    rec = vision_service.recognize(reg, img, settings, piece_conf=piece_conf, base_frac=base_frac,
                                   use_orientation_fix=use_orientation_fix)
    timings = dict(rec.timings)
    fen = vision_service.build_fen(rec.matrix, turn, castling, en_passant, halfmove, fullmove)
    fen_info = _fen_info(fen, rec.matrix)
    cnn, sf, comp = _moves_for(reg, fen_info, sf_time)
    timings["cnn_ms"] = cnn.elapsed_ms or 0.0
    timings["stockfish_ms"] = sf.elapsed_ms or 0.0
    images = schemas.ImagesOut()
    if include_images:
        t0 = time.perf_counter()
        images.detections = encode_b64(viz.draw_detections(img, rec.corners, rec.corner_info, rec.detections,
                                                           show_labels=show_box_labels),
                                       "jpeg", 88, settings.response_image_max_side)
        images.warped = encode_b64(cp.warp_board(img, rec.corners, 800), "jpeg", 92)
        images.labeled = encode_b64(viz.draw_labeled_board(img, rec.corners, rec.detections, rec.orientation_k,
                                                           size=settings.labeled_board_size), "png")
        images.board_svg = viz.board_svg(fen)
        timings["visualization_ms"] = (time.perf_counter() - t0) * 1000
    timings["total_ms"] = (time.perf_counter() - t_all) * 1000
    notes = ["Side to move, castling rights, en passant and move counters cannot be seen in a photo. "
             "Side to move comes from your selection; castling is inferred as in the notebook (a right is "
             "granted only when king and rook stand on their original squares); en passant '-' and counters '0 1'."]
    if any(c["estimated"] for c in rec.corner_info):
        notes.append("One board corner was not detected and was estimated from the other three (parallelogram).")
    n_sup = sum(d["status"] == "duplicate_suppressed" for d in rec.detections)
    if n_sup:
        notes.append(f"{n_sup} detection(s) landed on an already occupied square; the most confident one was kept.")
    if rec.orientation_k:
        notes.append(f"Orientation fix rotated the board by {rec.orientation_k * 90} degrees.")
    return schemas.AnalyzeResponse(
        image_size=[int(img.shape[1]), int(img.shape[0])], corners=_corners_out(rec),
        orientation_rotation=rec.orientation_k, detections=_detections_out(rec), pieces=_pieces_out(rec),
        matrix=rec.matrix, fen=fen_info, cnn=cnn, stockfish=sf, comparison=comp, images=images,
        settings_used={"base_frac": settings.base_frac if base_frac is None else base_frac,
                       "piece_conf": settings.piece_conf if piece_conf is None else piece_conf,
                       "corner_conf": settings.corner_conf, "imgsz": settings.piece_imgsz,
                       "use_orientation_fix": settings.use_orientation_fix if use_orientation_fix is None else use_orientation_fix,
                       "use_corner_refine": settings.use_corner_refine, "stockfish_time_s": sf_time,
                       "device": reg.device},
        timings_ms={k: round(v, 1) for k, v in timings.items()}, notes=notes)


@app.post("/analyze", response_model=schemas.AnalyzeResponse, tags=["analysis"],
          responses={400: {"model": schemas.ErrorResponse}, 413: {"model": schemas.ErrorResponse},
                     415: {"model": schemas.ErrorResponse}, 422: {"model": schemas.ErrorResponse},
                     503: {"model": schemas.ErrorResponse}})
async def analyze(request: Request,
                  file: UploadFile = File(..., description="Photo of a physical chessboard"),
                  side_to_move: str = Form("w", description="'w' or 'b'"),
                  castling: str = Form("auto", description="'auto' (notebook rule), '-' or e.g. 'KQkq'"),
                  en_passant: str = Form("-"),
                  halfmove: int = Form(0, ge=0),
                  fullmove: int = Form(1, ge=1),
                  piece_conf: Optional[float] = Form(None, ge=0.01, le=0.99),
                  base_frac: Optional[float] = Form(None, ge=0.0, le=0.5),
                  use_orientation_fix: Optional[bool] = Form(None),
                  stockfish_time: Optional[float] = Form(None, ge=0.05, le=10),
                  include_images: bool = Form(True),
                  show_box_labels: bool = Form(True)):
    reg = _registry(request)
    _require_vision(reg)
    turn = _parse_turn(side_to_move)
    castling = (castling or "auto").strip()
    if castling not in ("auto", "-") and (not set(castling) <= set("KQkq") or len(set(castling)) != len(castling)):
        raise HTTPException(422, "castling must be 'auto', '-' or a combination of K, Q, k, q")
    en_passant = (en_passant or "-").strip().lower()
    if en_passant != "-" and en_passant not in [f"{f}{r}" for f in "abcdefgh" for r in "36"]:
        raise HTTPException(422, "en_passant must be '-' or a square on rank 3 or 6 (e.g. 'e3')")
    data = await _read_upload(file)
    img = decode_image(data, file.filename, settings.allowed_extensions, settings.max_upload_bytes,
                       settings.min_image_side, settings.max_image_pixels)
    log.info("analyze: %s %dx%d turn=%s", file.filename, img.shape[1], img.shape[0], turn)
    return await run_in_threadpool(_analyze_sync, reg, img, turn, castling, en_passant, halfmove, fullmove,
                                   piece_conf, base_frac, use_orientation_fix,
                                   stockfish_time or settings.stockfish_time, include_images, show_box_labels)


@app.post("/moves", response_model=schemas.MovesResponse, tags=["analysis"])
async def moves(request: Request, body: schemas.MovesRequest):
    """CNN + Stockfish for a FEN (used by the frontend when the user changes the side to move or FEN metadata)."""
    reg = _registry(request)
    try:
        chess.Board(body.fen)
    except ValueError as e:
        raise HTTPException(422, f"Invalid FEN: {e}")
    if len(body.fen.split()) != 6:
        raise HTTPException(422, "FEN must have all 6 fields")
    fen_info = _fen_info(body.fen)
    cnn, sf, comp = await run_in_threadpool(_moves_for, reg, fen_info, body.stockfish_time or settings.stockfish_time)
    return schemas.MovesResponse(fen=fen_info, cnn=cnn, stockfish=sf, comparison=comp)


def _summary(reg, img, turn: str, include_images: bool):
    rec = vision_service.recognize(reg, img, settings)
    fen = cp.matrix_to_fen(rec.matrix, turn)
    s = schemas.RecognitionSummary(fen=_fen_info(fen, rec.matrix), pieces=_pieces_out(rec), corners=_corners_out(rec))
    if include_images:
        s.detections_image = encode_b64(viz.draw_detections(img, rec.corners, rec.corner_info, rec.detections, False),
                                        "jpeg", 85, 1200)
        s.labeled_image = encode_b64(viz.draw_labeled_board(img, rec.corners, rec.detections, rec.orientation_k,
                                                            size=960), "jpeg", 90)
        s.board_svg = viz.board_svg(fen, size=360)
    return rec, s


def _detect_sync(reg, img_a, img_b, turn: Optional[str], include_images: bool):
    t0 = time.perf_counter()
    try:
        rec_a, sum_a = _summary(reg, img_a, turn or "w", include_images)
    except vision_service.BoardNotFoundError as e:
        raise HTTPException(422, f"Before image: {e}")
    try:
        rec_b, sum_b = _summary(reg, img_b, ("b" if turn == "w" else "w") if turn else "w", include_images)
    except vision_service.BoardNotFoundError as e:
        raise HTTPException(422, f"After image: {e}")
    t1 = time.perf_counter()
    res = move_detection.detect(rec_a.matrix, rec_b.matrix, turn, settings.move_max_mismatches)
    if res["move"]:
        t = res["move"]["turn"]
        sum_a.fen = _fen_info(cp.matrix_to_fen(rec_a.matrix, t), rec_a.matrix)
        sum_b.fen = _fen_info(cp.matrix_to_fen(rec_b.matrix, "b" if t == "w" else "w"), rec_b.matrix)
        if include_images:
            sum_a.board_svg = viz.board_svg(sum_a.fen.fen, size=360)
            sum_b.board_svg = viz.board_svg(sum_b.fen.fen, size=360)
    move_svg = None
    if res["move"] and include_images:
        move_svg = viz.board_svg(sum_a.fen.fen, move_uci=res["move"]["uci"], size=480)
    keep = set(schemas.DetectedMoveOut.model_fields)
    return schemas.DetectMoveResponse(
        before=sum_a, after=sum_b, status=res["status"], message=res["message"],
        move=schemas.DetectedMoveOut(**{k: v for k, v in res["move"].items() if k in keep}) if res["move"] else None,
        closest_candidate=schemas.DetectedMoveOut(**{k: v for k, v in res["closest_candidate"].items() if k in keep})
        if res["closest_candidate"] else None,
        changed_squares=res["changed_squares"], move_board_svg=move_svg,
        timings_ms={"recognition_ms": round((t1 - t0) * 1000, 1),
                    "move_search_ms": round((time.perf_counter() - t1) * 1000, 1)})


@app.post("/detect-move", response_model=schemas.DetectMoveResponse, tags=["analysis"])
async def detect_move(request: Request,
                      before: UploadFile = File(..., description="photo BEFORE the move"),
                      after: UploadFile = File(..., description="photo AFTER the move"),
                      turn: str = Form("auto", description="side that moved: 'w', 'b' or 'auto' (try both)"),
                      include_images: bool = Form(True)):
    reg = _registry(request)
    _require_vision(reg)
    t = (turn or "auto").strip().lower()
    turn_v = None if t in ("auto", "", "none", "unknown") else _parse_turn(t)
    imgs = []
    for f in (before, after):
        data = await _read_upload(f)
        imgs.append(decode_image(data, f.filename, settings.allowed_extensions, settings.max_upload_bytes,
                                 settings.min_image_side, settings.max_image_pixels))
    return await run_in_threadpool(_detect_sync, reg, imgs[0], imgs[1], turn_v, include_images)


# --------------------------------------------------------------------------------------
# samples & metrics
# --------------------------------------------------------------------------------------
def _load_manifest() -> dict:
    p = settings.samples_dir / "manifest.json"
    if not p.exists():
        return {"samples": [], "move_pairs": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        log.error("bad samples manifest: %s", e)
        return {"samples": [], "move_pairs": []}


def _sample_entries(request: Request) -> list[schemas.SampleOut]:
    m = _load_manifest()
    out = []
    for s in m.get("samples", []):
        p = settings.samples_dir / s["folder"] / s["file"]
        if p.exists():
            out.append(schemas.SampleOut(**{**s, "url": str(request.url_for("get_sample", sample_id=s["id"]))}))
    return out


@app.get("/samples", response_model=schemas.SamplesResponse, tags=["samples"])
def list_samples(request: Request):
    samples = _sample_entries(request)
    ids = {s.id for s in samples}
    pairs = [p for p in _load_manifest().get("move_pairs", []) if p.get("before") in ids and p.get("after") in ids]
    msg = None if samples else ("No sample images installed yet. Run `python scripts/prepare_samples.py` "
                                "(see README) to fetch held-out test photos from the original dataset.")
    return schemas.SamplesResponse(samples=samples, move_pairs=pairs, message=msg)


@app.get("/samples/{sample_id}", tags=["samples"], name="get_sample")
def get_sample(sample_id: str, request: Request):
    for s in _load_manifest().get("samples", []):
        if s["id"] == sample_id:
            p = (settings.samples_dir / s["folder"] / s["file"]).resolve()
            if settings.samples_dir.resolve() not in p.parents or not p.is_file():
                break
            return FileResponse(p)
    raise HTTPException(404, f"Sample '{sample_id}' not found")


@app.get("/metrics", tags=["metrics"])
def metrics():
    out = {"results_json": None, "notebook": None, "sources": {}}
    if settings.results_json.exists():
        out["results_json"] = json.loads(settings.results_json.read_text(encoding="utf-8"))
        out["sources"]["results_json"] = str(settings.results_json.name)
    if settings.notebook_metrics_json.exists():
        out["notebook"] = json.loads(settings.notebook_metrics_json.read_text(encoding="utf-8"))
        out["sources"]["notebook"] = "backend/data/notebook_metrics.json (transcribed from notebook outputs)"
    if out["results_json"] is None and out["notebook"] is None:
        raise HTTPException(404, "No metrics files found (results.json missing)")
    return out


@app.get("/", include_in_schema=False)
def root():
    return {"name": "ChessVision AI API", "version": __version__, "docs": "/docs"}
