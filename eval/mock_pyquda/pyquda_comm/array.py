"""Mock pyquda_comm.array enforcing explicit backend= argument."""
from __future__ import annotations

from typing import Any

import numpy as np
import cupy as cp

_MISSING = object()


def arrayAsNumpy(data: Any, backend: Any = _MISSING) -> np.ndarray:
    """Convert backend array to NumPy ndarray. Requires explicit `backend` argument."""
    if backend is _MISSING:
        raise TypeError("arrayAsNumpy() missing 1 required positional argument: 'backend'")
    if backend not in ("cupy", "numpy", "torch", "dpnp"):
        raise ValueError(f"Unsupported backend: {backend!r}")
    if backend == "cupy":
        if isinstance(data, cp.ndarray):
            return data.get()
        return np.asarray(data)
    if backend == "numpy":
        if isinstance(data, cp.ndarray):
            raise TypeError(
                "Received CuPy device array while backend='numpy'; pass backend='cupy'."
            )
        return np.asarray(data)
    if isinstance(data, cp.ndarray):
        return data.get()
    return np.asarray(data)


def arrayDevice(data: Any, backend: str) -> Any:
    if backend == "cupy":
        return cp.asarray(data)
    return np.asarray(data)


def arrayCopy(data: Any, backend: str) -> Any:
    if backend == "cupy":
        return cp.asarray(data).copy()
    return np.array(data, copy=True)
