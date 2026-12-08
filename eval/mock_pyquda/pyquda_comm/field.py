"""Mock pyquda_comm.field layout helpers."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import cupy as cp

from _physics import eo_from_lexico, lexico_from_eo


def lexico(data: Any, axes: Sequence[int], dtype: Optional[Any] = None) -> Any:
    is_cp = isinstance(data, cp.ndarray)
    raw = data._data if is_cp else np.asarray(data)
    start = int(axes[0])
    out = lexico_from_eo(raw, tzyx_start=start)
    if dtype is not None:
        out = out.astype(dtype)
    return cp._from_numpy(out) if is_cp else out


def evenodd(data: Any, axes: Sequence[int], dtype: Optional[Any] = None) -> Any:
    is_cp = isinstance(data, cp.ndarray)
    raw = data._data if is_cp else np.asarray(data)
    start = int(axes[0])
    out = eo_from_lexico(raw, tzyx_start=start)
    if dtype is not None:
        out = out.astype(dtype)
    return cp._from_numpy(out) if is_cp else out


def cb2(data: Any, axes: Sequence[int], dtype: Optional[Any] = None) -> Any:
    return evenodd(data, axes, dtype=dtype)
