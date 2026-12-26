"""Shared overrides for the archived CIFAR experiments."""
import os
from pathlib import Path

ROOT = Path(os.getenv("MOE_ROOT", str(Path(__file__).resolve().parents[1]))).expanduser()
DATA = Path(os.getenv("MOE_DATA", str(ROOT / "data"))).expanduser()
USE_CUDA = os.getenv("MOE_USE_CUDA", "1").lower() not in {"0", "false", "no"}
