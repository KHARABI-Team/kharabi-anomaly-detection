"""KHARABI - industrial visual anomaly detection (autoencoder baseline vs PatchCore) and inspection system.

On macOS, PyTorch, scikit-learn and FAISS can each bundle their own OpenMP runtime; allowing duplicates
avoids the libomp abort. The nearest-neighbour search itself runs in PyTorch on macOS (src.patchcore)."""
import os
import sys

if sys.platform == "darwin":  # pragma: no cover - platform specific
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
