"""Locations for the 96 px desktop training pipeline."""

import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
RUN = Path(os.getenv("SIAMESE_RUN", PROJECT.parent / "gpu_run")).resolve()
SOURCE = RUN.parent / "孪生网络训练样本.zip"
