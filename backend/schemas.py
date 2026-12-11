"""Pydantic response / request schemas of the ChessVision AI API.

Images are returned inline as data URIs (`data:image/jpeg;base64,...` or `data:image/png;base64,...`),
so a single JSON response contains everything the frontend needs. The digital board is returned
as an SVG string. Pass `include_images=false` to /analyze to get JSON only.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    device: str
    vision_ready: bool
    policy_ready: bool
    stockfish_ready: bool


class ModelStatus(BaseModel):
    key: str
    name: str
    path: Optional[str]
    loaded: bool
    error: Optional[str] = None
    details: dict = Field(default_factory=dict)
    load_seconds: Optional[float] = None


class ModelsStatusResponse(BaseModel):
    device: str
    cuda_available: bool
    torch_version: Optional[str] = None
    ultralytics_version: Optional[str] = None
    python_chess_version: Optional[str] = None
    models: list[ModelStatus]
    inference_settings: dict
    stockfish_install_help: dict


class CornerOut(BaseModel):
    name: Literal["a8", "h8", "h1", "a1"]
    x: float
    y: float
    confidence: Optional[float] = Field(None, description="YOLO confidence of the corner box; null if estimated")
    estimated: bool = Field(False, description="True when this corner was completed as a parallelogram from the other three")


class DetectionOut(BaseModel):
    index: int
    piece_symbol: str
    piece: str
    color: Literal["White", "Black"]
    icon: str
    confidence: float = Field(..., description="YOLO detection confidence (0-1)")
    box: list[float] = Field(..., description="x0, y0, x1, y1 in original image pixels")
    anchor_image: list[float] = Field(..., description="piece base point used for mapping (image px)")
    anchor_board: list[float] = Field(..., description="the same point on the board plane, in squares (a8 corner = 0,0)")
    square: Optional[str] = Field(None, description="square the detection maps to (before orientation fix)")
    final_square: Optional[str] = None
    status: Literal["assigned", "duplicate_suppressed", "off_board"]


class PieceOut(BaseModel):
    square: str
    piece_symbol: str
    piece: str
    color: Literal["White", "Black"]
    icon: str
    confidence: float


class PieceCounts(BaseModel):
    total: int
    white: int
    black: int


class FenInfo(BaseModel):
    fen: str
    placement: str
    side_to_move: Literal["w", "b"]
    castling: str
    en_passant: str
    halfmove: int
    fullmove: int
    valid: bool
    problems: list[str]
    problem_messages: list[str]
    piece_counts: PieceCounts
    is_check: bool = False
    is_game_over: bool = False
    game_over_reason: Optional[str] = None


class MoveOut(BaseModel):
    rank: int
    uci: str
    san: str
    piece: Optional[str] = None
    piece_symbol: Optional[str] = None
    color: Optional[str] = None
    from_square: str
    to_square: str
    is_capture: bool = False
    captured_piece: Optional[str] = None
    is_check: bool = False
    is_checkmate: bool = False
    promotion: Optional[str] = None
    is_castling: bool = False
    legal: bool = True
    fen_after: Optional[str] = None
    # CNN
    probability: Optional[float] = Field(None, description="CNN softmax probability over legal moves")
    # Stockfish
    score_cp_white: Optional[int] = Field(None, description="centipawns from White's point of view")
    score_pawns_white: Optional[float] = None
    mate: Optional[int] = Field(None, description="mate in N (positive = White mates)")
    eval_text: Optional[str] = None
    depth: Optional[int] = None
    pv_san: list[str] = Field(default_factory=list)


class CNNResult(BaseModel):
    available: bool
    moves: list[MoveOut] = Field(default_factory=list)
    message: Optional[str] = None
    elapsed_ms: Optional[float] = None


class StockfishResult(BaseModel):
    available: bool
    moves: list[MoveOut] = Field(default_factory=list)
    message: Optional[str] = None
    engine: Optional[str] = None
    think_time_s: Optional[float] = None
    install_help: dict = Field(default_factory=dict)
    elapsed_ms: Optional[float] = None


class Comparison(BaseModel):
    available: bool
    cnn_top: Optional[MoveOut] = None
    stockfish_top: Optional[MoveOut] = None
    same_move: Optional[bool] = None
    stockfish_best_in_cnn_top3: Optional[bool] = None
    cnn_top_in_stockfish_top3: Optional[bool] = None
    cnn_top_eval_text: Optional[str] = None
    message: Optional[str] = None


class ImagesOut(BaseModel):
    detections: Optional[str] = Field(None, description="A. original image with detections (data URI)")
    warped: Optional[str] = Field(None, description="B. perspective-corrected 800x800 board (data URI)")
    labeled: Optional[str] = Field(None, description="C. labelled perspective-corrected board (PNG data URI)")
    board_svg: Optional[str] = Field(None, description="D. digital board (SVG markup)")


class AnalyzeResponse(BaseModel):
    image_size: list[int]
    corners: list[CornerOut]
    orientation_rotation: int = Field(0, description="k*90deg CCW rotation applied by the optional orientation fix")
    detections: list[DetectionOut]
    pieces: list[PieceOut]
    matrix: list[list[str]]
    fen: FenInfo
    cnn: CNNResult
    stockfish: StockfishResult
    comparison: Comparison
    images: ImagesOut
    settings_used: dict
    timings_ms: dict[str, float]
    notes: list[str] = Field(default_factory=list)


class MovesRequest(BaseModel):
    fen: str
    stockfish_time: Optional[float] = Field(None, ge=0.05, le=10)


class MovesResponse(BaseModel):
    fen: FenInfo
    cnn: CNNResult
    stockfish: StockfishResult
    comparison: Comparison


class RecognitionSummary(BaseModel):
    fen: FenInfo
    pieces: list[PieceOut]
    corners: list[CornerOut]
    detections_image: Optional[str] = None
    labeled_image: Optional[str] = None
    board_svg: Optional[str] = None


class DetectedMoveOut(BaseModel):
    uci: str
    san: str
    from_square: str
    to_square: str
    piece: Optional[str] = None
    color: Optional[str] = None
    is_capture: bool = False
    captured_piece: Optional[str] = None
    promotion: Optional[str] = None
    is_castling: bool = False
    turn: Literal["w", "b"]
    mismatches: int
    legal: bool
    before_position_valid: bool


class DetectMoveResponse(BaseModel):
    before: RecognitionSummary
    after: RecognitionSummary
    status: Literal["exact", "probable", "undetermined", "no_change"]
    message: str
    move: Optional[DetectedMoveOut] = None
    closest_candidate: Optional[DetectedMoveOut] = None
    changed_squares: list[dict]
    move_board_svg: Optional[str] = None
    timings_ms: dict[str, float]


class SampleOut(BaseModel):
    id: str
    file: str
    folder: Literal["dataset_test", "external"]
    title: str
    source: str
    image_id: Optional[int] = None
    game_id: Optional[int] = None
    move_id: Optional[int] = None
    split: Optional[str] = None
    category: Optional[str] = None
    side_to_move: Optional[Literal["w", "b"]] = None
    ground_truth_fen: Optional[str] = None
    n_pieces: Optional[int] = None
    license: Optional[str] = None
    url: str


class SamplesResponse(BaseModel):
    samples: list[SampleOut]
    move_pairs: list[dict] = Field(default_factory=list)
    message: Optional[str] = None


class ErrorResponse(BaseModel):
    detail: str
