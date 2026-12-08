"""Exact DeGrand-Rossi gamma matrix algebra & Hermitian idempotent projectors for mock PyQUDA."""
from __future__ import annotations

from typing import Any

import numpy as np
import cupy as cp

from _physics import G1, G2, G4, I4, gamma_matrix
from _state import STATE


def _to_active_backend(mat: np.ndarray) -> Any:
    if STATE.device_initialized and STATE.backend == "cupy":
        return cp.asarray(mat)
    return mat


def gamma(n: int) -> Any:
    """Return 4x4 DeGrand-Rossi gamma matrix for bitmask n in 0..15.

    Matches real PyQUDA: returns a CuPy device array once `core.init(..., backend='cupy')`
    has initialized the device, and a NumPy array otherwise.
    """
    return _to_active_backend(gamma_matrix(n))


_POLARIZE_PROJECTORS = {
    # Positive / negative parity projectors: P^2 = P, P^dag = P, rank = 2
    0: 0.5 * (I4 + G4),
    1: 0.5 * (I4 - G4),
    # Spin-z polarization projectors: (i * G1 @ G2)^2 = I4, Hermitian -> P^2 = P, P^dag = P, rank = 2
    2: 0.5 * (I4 + 1j * (G1 @ G2)),
    3: 0.5 * (I4 - 1j * (G1 @ G2)),
}


def polarize(n: int) -> Any:
    """Return a valid Hermitian idempotent rank-2 spin/parity projector for index n in 0..3."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or int(n) not in _POLARIZE_PROJECTORS:
        raise ValueError(
            f"Unsupported polarize index {n!r}; supported projector indices are 0 (P+), 1 (P-), "
            "2 ((I + i*g1*g2)/2), 3 ((I - i*g1*g2)/2)."
        )
    return _to_active_backend(_POLARIZE_PROJECTORS[int(n)].copy())


class Gamma:
    """Matrix wrapper matching pyquda_utils.gamma.Gamma."""

    def __init__(self, index: Any, factor: complex = 1.0) -> None:
        if isinstance(index, np.ndarray):
            self._mat = np.asarray(index, dtype=np.complex128)
            self.index = -1
        else:
            self.index = int(index)
            self._mat = complex(factor) * gamma_matrix(self.index)
        self.factor = complex(factor)

    @property
    def matrix(self) -> np.ndarray:
        return self._mat.copy()

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._mat, dtype=dtype)

    def _to_mat(self, other: Any) -> np.ndarray:
        if isinstance(other, Gamma):
            return other._mat
        return np.asarray(other, dtype=np.complex128)

    def __matmul__(self, other: Any) -> "Gamma":
        return Gamma(self._mat @ self._to_mat(other))

    def __rmatmul__(self, other: Any) -> "Gamma":
        return Gamma(self._to_mat(other) @ self._mat)

    def __add__(self, other: Any) -> "Gamma":
        return Gamma(self._mat + self._to_mat(other))

    def __sub__(self, other: Any) -> "Gamma":
        return Gamma(self._mat - self._to_mat(other))

    def __mul__(self, other: Any) -> "Gamma":
        if np.isscalar(other):
            return Gamma(self._mat * other)
        return Gamma(self._mat * self._to_mat(other))

    def __rmul__(self, other: Any) -> "Gamma":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "Gamma":
        return Gamma(self._mat / other)

    def __neg__(self) -> "Gamma":
        return Gamma(-self._mat)
