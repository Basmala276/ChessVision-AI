"""
Central configuration for the ChessVision AI backend.

Every value can be overridden with an environment variable (or a `.env` file in the project
root). Defaults reproduce the settings of the executed Kaggle notebook exactly:

    BASE_FRAC          = 0.05   (notebook cell 18: chosen on the train split, also in results.json)
    CORNER_IMGSZ       = 1024   (notebook cell 5)
    PIECE_IMGSZ        = 1024   (notebook cell 5)
    CORNER_CONF        = 0.05   (notebook cell 24, `_corners_once`)
    CORNER_MAX_DET     = 20     (notebook cell 24)
    PIECE_CONF         = 0.35   (notebook cell 28, `PIECE_CONF`)
    PIECE_MAX_DET      = 64     (notebook cell 28)
    USE_CORNER_REFINE  = False  (notebook cell 24: decided on validation games)
    USE_ORIENTATION_FIX= False  (notebook cell 29 / results.json: decided on validation games)
    STOCKFISH_TIME     = 0.3 s, 3 lines (notebook cells 32 and 40)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:  # optional: python-dotenv
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except Exception:  # pragma: no cover - dotenv is optional
    pass


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else default


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    if not v:
        return default
    p = Path(v).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass
class Settings:
    # ---- paths -------------------------------------------------------------------------
    models_dir: Path = field(default_factory=lambda: _env_path("CHESSVISION_MODELS_DIR", PROJECT_ROOT / "models"))
    corner_weights: Path | None = None
    piece_weights: Path | None = None
    policy_weights: Path | None = None
    samples_dir: Path = field(default_factory=lambda: _env_path("CHESSVISION_SAMPLES_DIR", PROJECT_ROOT / "samples"))
    results_json: Path = field(default_factory=lambda: _env_path("CHESSVISION_RESULTS_JSON", PROJECT_ROOT / "results.json"))
    notebook_metrics_json: Path = field(default_factory=lambda: PROJECT_ROOT / "backend" / "data" / "notebook_metrics.json")

    # ---- device ------------------------------------------------------------------------
    # "auto" -> CUDA when available, otherwise CPU. Can be "cpu", "cuda", "cuda:0", ...
    device: str = field(default_factory=lambda: os.environ.get("CHESSVISION_DEVICE", "auto"))

    # ---- recognition (values from the notebook) ---------------------------------------
    base_frac: float = field(default_factory=lambda: _env_float("CHESSVISION_BASE_FRAC", 0.05))
    corner_imgsz: int = field(default_factory=lambda: _env_int("CHESSVISION_CORNER_IMGSZ", 1024))
    piece_imgsz: int = field(default_factory=lambda: _env_int("CHESSVISION_PIECE_IMGSZ", 1024))
    corner_conf: float = field(default_factory=lambda: _env_float("CHESSVISION_CORNER_CONF", 0.05))
    corner_max_det: int = field(default_factory=lambda: _env_int("CHESSVISION_CORNER_MAX_DET", 20))
    piece_conf: float = field(default_factory=lambda: _env_float("CHESSVISION_PIECE_CONF", 0.35))
    piece_max_det: int = field(default_factory=lambda: _env_int("CHESSVISION_PIECE_MAX_DET", 64))
    use_corner_refine: bool = field(default_factory=lambda: _env_bool("CHESSVISION_USE_CORNER_REFINE", False))
    use_orientation_fix: bool = field(default_factory=lambda: _env_bool("CHESSVISION_USE_ORIENTATION_FIX", False))
    board_margin: float = 0.25  # chess_pipeline.boxes_to_matrix default (squares)

    # ---- move prediction ---------------------------------------------------------------
    policy_top_k: int = 3
    stockfish_path: str | None = field(default_factory=lambda: os.environ.get("STOCKFISH_PATH") or None)
    stockfish_time: float = field(default_factory=lambda: _env_float("STOCKFISH_TIME", 0.3))
    stockfish_lines: int = 3
    stockfish_threads: int = field(default_factory=lambda: _env_int("STOCKFISH_THREADS", 2))
    stockfish_hash_mb: int = field(default_factory=lambda: _env_int("STOCKFISH_HASH_MB", 128))

    # ---- move detection ----------------------------------------------------------------
    # The notebook's detect_move returns the legal move whose result differs least from the
    # second board. We only *report* it as detected when that difference is small.
    move_max_mismatches: int = field(default_factory=lambda: _env_int("CHESSVISION_MOVE_MAX_MISMATCHES", 2))

    # ---- API limits --------------------------------------------------------------------
    max_upload_mb: float = field(default_factory=lambda: _env_float("CHESSVISION_MAX_UPLOAD_MB", 20))
    min_image_side: int = 64
    max_image_pixels: int = 60_000_000
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
    response_image_max_side: int = field(default_factory=lambda: _env_int("CHESSVISION_RESPONSE_IMAGE_MAX_SIDE", 1600))
    labeled_board_size: int = 1200

    def __post_init__(self) -> None:
        self.corner_weights = self.corner_weights or _env_path("CORNER_WEIGHTS", self.models_dir / "corners_best.pt")
        self.piece_weights = self.piece_weights or _env_path("PIECE_WEIGHTS", self.models_dir / "pieces_best.pt")
        self.policy_weights = self.policy_weights or _env_path("POLICY_WEIGHTS", self.models_dir / "move_policy.pt")

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def resolve_device(requested: str = "auto") -> str:
    """'auto' -> 'cuda' if torch sees a GPU else 'cpu'."""
    import torch

    requested = (requested or "auto").lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


settings = Settings()
