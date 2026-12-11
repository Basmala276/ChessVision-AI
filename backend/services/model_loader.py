"""
Loads the three trained models once (at FastAPI startup) and keeps them in memory.

* corners_best.pt  -> Ultralytics YOLO detector, 4 classes {0:a8, 1:h8, 2:h1, 3:a1}
* pieces_best.pt   -> Ultralytics YOLO detector, 12 classes {0:P ... 5:K, 6:p ... 11:k}
* move_policy.pt   -> state_dict of `chess_pipeline.build_policy_net()` (18x8x8 -> 4096 logits),
                      loaded with `chess_pipeline.MovePredictor` exactly like the notebook.
* Stockfish        -> external engine found on PATH or via STOCKFISH_PATH (optional).

Missing files never crash the server: the registry records the error and the endpoints
that need the model answer with HTTP 503 and a helpful message.
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.config import Settings, resolve_device
from backend.utils import chess_pipeline as cp

log = logging.getLogger("chessvision.models")

EXPECTED_CORNER_NAMES = {0: "a8", 1: "h8", 2: "h1", 3: "a1"}
EXPECTED_PIECE_NAMES = dict(cp.YOLO_PIECE_NAMES)


@dataclass
class ModelState:
    name: str
    path: str | None
    loaded: bool = False
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    load_seconds: float | None = None


def find_stockfish_path(configured: str | None) -> str | None:
    """STOCKFISH_PATH first, then the notebook's own search (`cp.find_stockfish`), then common
    Windows / macOS locations."""
    if configured:
        p = Path(configured).expanduser()
        if p.is_file():
            return str(p)
        found = shutil.which(configured)
        if found:
            return found
        return None  # an explicit path that does not exist is reported as an error
    p = cp.find_stockfish()
    if p:
        return p
    candidates = [
        "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish",
        r"C:\stockfish\stockfish.exe", r"C:\Program Files\Stockfish\stockfish.exe",
    ]
    for name in ("stockfish.exe", "stockfish-windows-x86-64-avx2.exe", "stockfish-windows-x86-64.exe"):
        w = shutil.which(name)
        if w:
            return w
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = "cpu"
        self.corner_model = None
        self.piece_model = None
        self.move_predictor: cp.MovePredictor | None = None
        self.stockfish: cp.StockfishAdvisor | None = None
        self.states: dict[str, ModelState] = {}
        # YOLO / torch / the Stockfish process are not safe to share between threads
        self.vision_lock = threading.Lock()
        self.policy_lock = threading.Lock()
        self.stockfish_lock = threading.Lock()
        self.loaded_at: float | None = None

    # ------------------------------------------------------------------------------------
    def load_all(self) -> None:
        s = self.settings
        try:
            self.device = resolve_device(s.device)
        except Exception as e:  # torch missing
            log.error("torch unavailable: %s", e)
            self.device = "cpu"
        log.info("Inference device: %s", self.device)
        self._load_yolo("corners", s.corner_weights, EXPECTED_CORNER_NAMES)
        self._load_yolo("pieces", s.piece_weights, EXPECTED_PIECE_NAMES)
        self._load_policy(s.policy_weights)
        self._start_stockfish()
        self.loaded_at = time.time()

    def _load_yolo(self, key: str, path: Path, expected_names: dict[int, str]) -> None:
        st = ModelState(name=f"{key}_best.pt", path=str(path))
        self.states[key] = st
        if not Path(path).is_file():
            st.error = f"Weight file not found: {path}. Copy {Path(path).name} into the models/ folder."
            log.error(st.error)
            return
        t0 = time.time()
        try:
            from ultralytics import YOLO

            model = YOLO(str(path))
            names = {int(k): str(v) for k, v in model.names.items()}
            if names != expected_names:
                st.error = f"Unexpected class names {names}; expected {expected_names}"
                log.error(st.error)
                return
            if self.device != "cpu":
                model.to(self.device)
            st.details = {"task": model.task, "classes": names}
            setattr(self, f"{'corner' if key == 'corners' else 'piece'}_model", model)
            st.loaded = True
            st.load_seconds = round(time.time() - t0, 2)
            log.info("Loaded %s in %.2fs (%s)", path, st.load_seconds, names)
        except Exception as e:
            st.error = f"Could not load {path}: {e}"
            log.exception(st.error)

    def _load_policy(self, path: Path) -> None:
        st = ModelState(name="move_policy.pt", path=str(path))
        self.states["policy"] = st
        if not Path(path).is_file():
            st.error = f"Weight file not found: {path}. Copy move_policy.pt into the models/ folder."
            log.error(st.error)
            return
        t0 = time.time()
        try:
            # Exactly the notebook procedure: build_policy_net(64, 6) + load_state_dict(torch.load(...))
            self.move_predictor = cp.MovePredictor(str(path), device=self.device)
            n_params = sum(p.numel() for p in self.move_predictor.net.parameters())
            st.details = {"architecture": "PolicyNet: stem conv 18->64, 6 residual blocks (64 ch), "
                                          "1x1 conv 64->32, Linear 2048->4096",
                          "parameters": int(n_params), "input": "18x8x8 planes", "output": "4096 = from*64+to"}
            st.loaded = True
            st.load_seconds = round(time.time() - t0, 2)
            log.info("Loaded policy network %s (%d parameters)", path, n_params)
        except Exception as e:
            st.error = f"Could not load {path}: {e}"
            log.exception(st.error)

    def _start_stockfish(self) -> None:
        s = self.settings
        path = find_stockfish_path(s.stockfish_path)
        st = ModelState(name="Stockfish engine (external)", path=path)
        self.states["stockfish"] = st
        if path is None:
            st.error = ("Stockfish executable not found"
                        + (f" at STOCKFISH_PATH={s.stockfish_path}" if s.stockfish_path else "")
                        + ". Install it and/or set STOCKFISH_PATH (see README > Stockfish).")
            log.warning(st.error)
            return
        try:
            self.stockfish = cp.StockfishAdvisor(path, threads=s.stockfish_threads, hash_mb=s.stockfish_hash_mb)
            st.details = {"engine": self.stockfish.engine.id.get("name", "Stockfish")}
            st.loaded = True
            log.info("Stockfish started: %s (%s)", path, st.details["engine"])
        except Exception as e:
            st.error = f"Could not start Stockfish at {path}: {e}"
            self.stockfish = None
            log.exception(st.error)

    def restart_stockfish(self) -> None:
        with self.stockfish_lock:
            try:
                if self.stockfish:
                    self.stockfish.close()
            except Exception:
                pass
            self.stockfish = None
            self._start_stockfish()

    # ------------------------------------------------------------------------------------
    @property
    def vision_ready(self) -> bool:
        return self.corner_model is not None and self.piece_model is not None

    @property
    def policy_ready(self) -> bool:
        return self.move_predictor is not None

    @property
    def stockfish_ready(self) -> bool:
        return self.stockfish is not None

    def close(self) -> None:
        if self.stockfish is not None:
            try:
                self.stockfish.close()
            except Exception:
                pass
            self.stockfish = None
