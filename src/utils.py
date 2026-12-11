"""Shared utilities: paths, deterministic seeding, hardware detection, logging, JSON I/O."""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_ROOT = CODE_ROOT.parent
DATA_RAW = CODE_ROOT / "data" / "raw"
DATA_PROC = CODE_ROOT / "data" / "processed"
CACHE = CODE_ROOT / "cache"
MODELS_CACHE = CODE_ROOT / "models_cache"
RESULTS = SUBMISSION_ROOT / "results"
FIGURES = SUBMISSION_ROOT / "figures"
TABLES = SUBMISSION_ROOT / "tables"
LOGS = RESULTS / "experiment_logs"

# Seeds are fixed a priori (declared in config/preregistration.yaml before any full run).
SEEDS = [11, 22, 33, 44, 55]
EVAL_SAMPLING_SEED = 12345


def ensure_dirs() -> None:
    for p in [DATA_PROC, CACHE, RESULTS, FIGURES, TABLES, LOGS]:
        p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def get_device(prefer: str | None = None):
    """Automatically select CUDA, Apple-Silicon MPS, or CPU."""
    import torch

    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_logger(name: str) -> logging.Logger:
    ensure_dirs()
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(LOGS / f"{name}.log")
        fh.setFormatter(fmt)
        logger.addHandler(sh)
        logger.addHandler(fh)
    return logger


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_np_default)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)
