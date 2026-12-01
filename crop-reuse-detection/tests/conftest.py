"""Pytest configuration ensuring deterministic module path and Windows DLL load order."""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Preload numpy and torch before faiss on Windows to prevent OpenMP/DLL init conflicts
import numpy  # noqa: E402, F401
import torch  # noqa: E402, F401
import faiss  # noqa: E402, F401
