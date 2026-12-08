"""Strict CuPy CPU mock matching real CuPy host/device semantics.

Matches real CuPy (NEP-13 / NEP-18):
- Implicit conversion to NumPy via __array__ (e.g. `np.asarray(cp_arr)`) raises
  TypeError("Implicit conversion to a NumPy array is not allowed. Please use '.get()'...").
- NumPy ufunc & array-function dispatch (`np.sum(cp_arr)`, `np.isfinite(cp_arr)`, etc.)
  succeeds on device when all array operands are CuPy (returning CuPy `ndarray`), and
  rejects mixed host NumPy + device CuPy operands.
- `cp.ndarray(shape, dtype=...)` matches real CuPy's shape-allocating constructor.
- `cp.asarray(host_arr)` copies host memory (no shared host/device aliasing).
- `cp.random.default_rng()` returns a generator producing device `cp.ndarray` outputs.
"""
from __future__ import annotations

import builtins
from typing import Any, Sequence, Tuple

import numpy as np

# Dtypes
complex128 = np.complex128
complex64 = np.complex64
float64 = np.float64
float32 = np.float32
int64 = np.int64
int32 = np.int32
uint8 = np.uint8
bool_ = np.bool_
pi = np.pi

_IMPLICIT_NUMPY_MSG = (
    "Implicit conversion to a NumPy array is not allowed. "
    "Please use '.get()' to construct a NumPy array explicitly."
)


def _from_numpy(arr: np.ndarray) -> "ndarray":
    obj = ndarray.__new__(ndarray)
    obj._data = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
    return obj


def _unwrap(x: Any) -> Any:
    if isinstance(x, ndarray):
        return x._data
    if isinstance(x, (list, tuple)):
        return type(x)(_unwrap(v) for v in x)
    return x


def _wrap(arr: Any) -> Any:
    if isinstance(arr, ndarray):
        return arr
    if isinstance(arr, (np.ndarray, np.generic)):
        return _from_numpy(np.asarray(arr))
    if isinstance(arr, tuple):
        return tuple(_wrap(v) for v in arr)
    if isinstance(arr, list):
        return [_wrap(v) for v in arr]
    return arr


def _has_host_ndarray(obj: Any) -> bool:
    if isinstance(obj, ndarray):
        return False
    if isinstance(obj, np.ndarray):
        return True
    if isinstance(obj, (list, tuple)):
        return builtins.any(_has_host_ndarray(v) for v in obj)
    if isinstance(obj, dict):
        return builtins.any(_has_host_ndarray(v) for v in obj.values())
    return False


def _reject_host_ndarray(*objs: Any) -> None:
    if builtins.any(_has_host_ndarray(x) for x in objs):
        raise TypeError(_IMPLICIT_NUMPY_MSG)


class ndarray:
    """Mock CuPy GPU ndarray backed by an isolated NumPy buffer."""

    __slots__ = ("_data",)

    def __init__(self, shape: Any, dtype: Any = float64, order: str = "C") -> None:
        if isinstance(shape, (int, np.integer)):
            shp: Tuple[int, ...] = (int(shape),)
        elif isinstance(shape, (tuple, list)):
            shp = tuple(int(v) for v in shape)
        else:
            raise TypeError(f"cupy.ndarray() expected shape tuple/int, got {type(shape).__name__}")
        self._data: np.ndarray = np.empty(shp, dtype=dtype, order=order)

    # STRICT CuPy behavior: forbid implicit NumPy conversion!
    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise TypeError(_IMPLICIT_NUMPY_MSG)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        # Match real CuPy: reject mixed host NumPy arrays in inputs AND kwargs (including where=/out=)
        _reject_host_ndarray(inputs, kwargs)
        out = kwargs.pop("out", None)
        raw_inputs = [_unwrap(x) for x in inputs]
        raw_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        if out is not None:
            raw_kwargs["out"] = tuple(_unwrap(x) for x in out)
        res = getattr(ufunc, method)(*raw_inputs, **raw_kwargs)
        if out is not None:
            return out[0] if len(out) == 1 else out
        return _wrap(res)

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        # Reject implicit host conversions and mixed host/device calls
        if func in (np.asarray, np.array, np.asanyarray, np.ascontiguousarray, np.savetxt):
            raise TypeError(_IMPLICIT_NUMPY_MSG)
        _reject_host_ndarray(args, kwargs)
        raw_args = tuple(_unwrap(x) for x in args)
        raw_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        res = func(*raw_args, **raw_kwargs)
        return _wrap(res)

    # Explicit host transfer
    def get(self) -> np.ndarray:
        return self._data.copy()

    # Properties
    @property
    def shape(self) -> Tuple[int, ...]:
        return self._data.shape

    @property
    def dtype(self) -> np.dtype:
        return self._data.dtype

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def size(self) -> int:
        return self._data.size

    @property
    def nbytes(self) -> int:
        return self._data.nbytes

    @property
    def T(self) -> "ndarray":
        return _from_numpy(self._data.T)

    @property
    def real(self) -> "ndarray":
        return _from_numpy(self._data.real)

    @property
    def imag(self) -> "ndarray":
        return _from_numpy(self._data.imag)

    def copy(self) -> "ndarray":
        return _from_numpy(self._data.copy())

    def conj(self) -> "ndarray":
        return _from_numpy(self._data.conj())

    def conjugate(self) -> "ndarray":
        return _from_numpy(self._data.conjugate())

    def astype(self, dtype: Any, copy: bool = True) -> "ndarray":
        return _from_numpy(self._data.astype(dtype, copy=copy))

    def reshape(self, *shape: Any, **kwargs: Any) -> "ndarray":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            return _from_numpy(self._data.reshape(shape[0], **kwargs))
        return _from_numpy(self._data.reshape(*shape, **kwargs))

    def transpose(self, *axes: Any) -> "ndarray":
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            return _from_numpy(self._data.transpose(axes[0]))
        return _from_numpy(self._data.transpose(*axes))

    def ravel(self) -> "ndarray":
        return _from_numpy(self._data.ravel())

    def flatten(self) -> "ndarray":
        return _from_numpy(self._data.flatten())

    def sum(self, axis: Any = None, dtype: Any = None, keepdims: bool = False) -> "ndarray":
        return _from_numpy(np.asarray(self._data.sum(axis=axis, dtype=dtype, keepdims=keepdims)))

    def mean(self, axis: Any = None, dtype: Any = None, keepdims: bool = False) -> "ndarray":
        return _from_numpy(np.asarray(self._data.mean(axis=axis, dtype=dtype, keepdims=keepdims)))

    def max(self, axis: Any = None, keepdims: bool = False) -> "ndarray":
        return _from_numpy(np.asarray(self._data.max(axis=axis, keepdims=keepdims)))

    def min(self, axis: Any = None, keepdims: bool = False) -> "ndarray":
        return _from_numpy(np.asarray(self._data.min(axis=axis, keepdims=keepdims)))

    def item(self, *args: Any) -> Any:
        return self._data.item(*args)

    def fill(self, value: Any) -> None:
        self._data.fill(_unwrap(value))

    def tolist(self) -> Any:
        return self._data.tolist()

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def __repr__(self) -> str:
        return f"cupy.ndarray(shape={self.shape}, dtype={self.dtype})"

    def __getitem__(self, key: Any) -> Any:
        res = self._data[_unwrap(key)]
        return _from_numpy(np.asarray(res))

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[_unwrap(key)] = _unwrap(value)

    def __neg__(self) -> "ndarray":
        return _from_numpy(-self._data)

    def __pos__(self) -> "ndarray":
        return _from_numpy(+self._data)

    def __abs__(self) -> "ndarray":
        return _from_numpy(np.abs(self._data))

    def __add__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data + _unwrap(other))

    def __radd__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(_unwrap(other) + self._data)

    def __sub__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data - _unwrap(other))

    def __rsub__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(_unwrap(other) - self._data)

    def __mul__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data * _unwrap(other))

    def __rmul__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(_unwrap(other) * self._data)

    def __truediv__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data / _unwrap(other))

    def __rtruediv__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(_unwrap(other) / self._data)

    def __pow__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data ** _unwrap(other))

    def __matmul__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data @ _unwrap(other))

    def __rmatmul__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(_unwrap(other) @ self._data)

    def __iadd__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        self._data += _unwrap(other)
        return self

    def __isub__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        self._data -= _unwrap(other)
        return self

    def __imul__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        self._data *= _unwrap(other)
        return self

    def __itruediv__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        self._data /= _unwrap(other)
        return self

    def __eq__(self, other: Any) -> "ndarray":  # type: ignore[override]
        _reject_host_ndarray(other)
        return _from_numpy(self._data == _unwrap(other))

    def __ne__(self, other: Any) -> "ndarray":  # type: ignore[override]
        _reject_host_ndarray(other)
        return _from_numpy(self._data != _unwrap(other))

    def __lt__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data < _unwrap(other))

    def __le__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data <= _unwrap(other))

    def __gt__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data > _unwrap(other))

    def __ge__(self, other: Any) -> "ndarray":
        _reject_host_ndarray(other)
        return _from_numpy(self._data >= _unwrap(other))


# ---------------------------------------------------------------------------
# Top-level CuPy functions
# ---------------------------------------------------------------------------

def asarray(a: Any, dtype: Any = None) -> ndarray:
    if isinstance(a, ndarray):
        if dtype is None or a.dtype == np.dtype(dtype):
            return a
        return _from_numpy(a._data.astype(dtype, copy=True))
    # Host -> device upload MUST copy to preserve host/device memory isolation!
    return _from_numpy(np.array(_unwrap(a), dtype=dtype, copy=True))


def array(a: Any, dtype: Any = None, copy: bool = True) -> ndarray:
    if isinstance(a, ndarray) and not copy and (dtype is None or a.dtype == np.dtype(dtype)):
        return a
    return _from_numpy(np.array(_unwrap(a), dtype=dtype, copy=True))


def asnumpy(a: Any) -> np.ndarray:
    if isinstance(a, ndarray):
        return a.get()
    return np.asarray(a)


def zeros(shape: Any, dtype: Any = float64) -> ndarray:
    return _from_numpy(np.zeros(shape, dtype=dtype))


def ones(shape: Any, dtype: Any = float64) -> ndarray:
    return _from_numpy(np.ones(shape, dtype=dtype))


def empty(shape: Any, dtype: Any = float64) -> ndarray:
    return _from_numpy(np.empty(shape, dtype=dtype))


def full(shape: Any, fill_value: Any, dtype: Any = None) -> ndarray:
    return _from_numpy(np.full(shape, _unwrap(fill_value), dtype=dtype))


def zeros_like(a: Any, dtype: Any = None) -> ndarray:
    return _from_numpy(np.zeros_like(_unwrap(a), dtype=dtype))


def ones_like(a: Any, dtype: Any = None) -> ndarray:
    return _from_numpy(np.ones_like(_unwrap(a), dtype=dtype))


def eye(N: int, M: Any = None, k: int = 0, dtype: Any = float64) -> ndarray:
    return _from_numpy(np.eye(N, M=M, k=k, dtype=dtype))


def arange(*args: Any, **kwargs: Any) -> ndarray:
    return _from_numpy(np.arange(*args, **kwargs))


def linspace(*args: Any, **kwargs: Any) -> ndarray:
    return _from_numpy(np.linspace(*args, **kwargs))


def copy(a: Any) -> ndarray:
    return _from_numpy(np.copy(_unwrap(a)))


def take(a: Any, indices: Any, axis: Any = None) -> ndarray:
    return _from_numpy(np.take(_unwrap(a), _unwrap(indices), axis=axis))


def sum(a: Any, axis: Any = None, dtype: Any = None, keepdims: bool = False) -> ndarray:
    return _from_numpy(np.asarray(np.sum(_unwrap(a), axis=axis, dtype=dtype, keepdims=keepdims)))


def mean(a: Any, axis: Any = None, dtype: Any = None, keepdims: bool = False) -> ndarray:
    return _from_numpy(np.asarray(np.mean(_unwrap(a), axis=axis, dtype=dtype, keepdims=keepdims)))


def real(a: Any) -> ndarray:
    return _from_numpy(np.real(_unwrap(a)))


def imag(a: Any) -> ndarray:
    return _from_numpy(np.imag(_unwrap(a)))


def conj(a: Any) -> ndarray:
    return _from_numpy(np.conj(_unwrap(a)))


def conjugate(a: Any) -> ndarray:
    return _from_numpy(np.conjugate(_unwrap(a)))


def abs(a: Any) -> ndarray:
    return _from_numpy(np.abs(_unwrap(a)))


def sqrt(a: Any) -> ndarray:
    return _from_numpy(np.sqrt(_unwrap(a)))


def exp(a: Any) -> ndarray:
    return _from_numpy(np.exp(_unwrap(a)))


def dot(a: Any, b: Any) -> ndarray:
    _reject_host_ndarray(a, b)
    return _from_numpy(np.dot(_unwrap(a), _unwrap(b)))


def matmul(a: Any, b: Any) -> ndarray:
    _reject_host_ndarray(a, b)
    return _from_numpy(np.matmul(_unwrap(a), _unwrap(b)))


def einsum(subscripts: str, *operands: Any, **kwargs: Any) -> ndarray:
    _reject_host_ndarray(operands)
    raw = [_unwrap(op) for op in operands]
    return _from_numpy(np.asarray(np.einsum(subscripts, *raw, **kwargs)))


def trace(a: Any, offset: int = 0, axis1: int = 0, axis2: int = 1, dtype: Any = None) -> ndarray:
    return _from_numpy(np.asarray(np.trace(_unwrap(a), offset=offset, axis1=axis1, axis2=axis2, dtype=dtype)))


def transpose(a: Any, axes: Any = None) -> ndarray:
    return _from_numpy(np.transpose(_unwrap(a), axes=axes))


def reshape(a: Any, newshape: Any) -> ndarray:
    return _from_numpy(np.reshape(_unwrap(a), newshape))


def stack(arrays: Sequence[Any], axis: int = 0) -> ndarray:
    _reject_host_ndarray(arrays)
    return _from_numpy(np.stack([_unwrap(x) for x in arrays], axis=axis))


def concatenate(arrays: Sequence[Any], axis: int = 0) -> ndarray:
    _reject_host_ndarray(arrays)
    return _from_numpy(np.concatenate([_unwrap(x) for x in arrays], axis=axis))


def vstack(tup: Sequence[Any]) -> ndarray:
    _reject_host_ndarray(tup)
    return _from_numpy(np.vstack([_unwrap(x) for x in tup]))


def column_stack(tup: Sequence[Any]) -> ndarray:
    _reject_host_ndarray(tup)
    return _from_numpy(np.column_stack([_unwrap(x) for x in tup]))


def where(condition: Any, x: Any = None, y: Any = None) -> Any:
    _reject_host_ndarray(condition, x, y)
    if x is None and y is None:
        return tuple(_from_numpy(a) for a in np.where(_unwrap(condition)))
    return _from_numpy(np.where(_unwrap(condition), _unwrap(x), _unwrap(y)))


def isfinite(x: Any) -> ndarray:
    return _from_numpy(np.isfinite(_unwrap(x)))


def all(a: Any, axis: Any = None, keepdims: bool = False) -> ndarray:
    return _from_numpy(np.asarray(np.all(_unwrap(a), axis=axis, keepdims=keepdims)))


def any(a: Any, axis: Any = None, keepdims: bool = False) -> ndarray:
    return _from_numpy(np.asarray(np.any(_unwrap(a), axis=axis, keepdims=keepdims)))


def allclose(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    return bool(np.allclose(_unwrap(a), _unwrap(b), rtol=rtol, atol=atol))


# ---------------------------------------------------------------------------
# cp.random submodule
# ---------------------------------------------------------------------------

class Generator:
    """CuPy-compatible RNG wrapper returning device cupy.ndarray outputs."""

    def __init__(self, seed: Any = None) -> None:
        self._gen = np.random.default_rng(seed)

    def random(self, size: Any = None, dtype: Any = float64) -> ndarray:
        return _from_numpy(np.asarray(self._gen.random(size=size), dtype=dtype))

    def normal(self, loc: float = 0.0, scale: float = 1.0, size: Any = None, dtype: Any = float64) -> ndarray:
        return _from_numpy(np.asarray(self._gen.normal(loc=loc, scale=scale, size=size), dtype=dtype))

    def standard_normal(self, size: Any = None, dtype: Any = float64) -> ndarray:
        return _from_numpy(np.asarray(self._gen.standard_normal(size=size), dtype=dtype))

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Any = None, dtype: Any = float64) -> ndarray:
        return _from_numpy(np.asarray(self._gen.uniform(low=low, high=high, size=size), dtype=dtype))

    def integers(
        self,
        low: int,
        high: Any = None,
        size: Any = None,
        dtype: Any = int64,
        endpoint: bool = False,
    ) -> ndarray:
        return _from_numpy(
            np.asarray(self._gen.integers(low, high=high, size=size, dtype=dtype, endpoint=endpoint))
        )

    def choice(self, a: Any, size: Any = None, replace: bool = True, p: Any = None) -> ndarray:
        return _from_numpy(
            np.asarray(self._gen.choice(_unwrap(a), size=size, replace=replace, p=_unwrap(p)))
        )


class _RandomModule:
    def __init__(self) -> None:
        self._rng = np.random.RandomState(42)

    def seed(self, s: Any = None) -> None:
        self._rng = np.random.RandomState(s)

    def randint(self, low: int, high: Any = None, size: Any = None, dtype: Any = int64) -> ndarray:
        return _from_numpy(np.asarray(self._rng.randint(low, high=high, size=size, dtype=dtype)))

    def randn(self, *args: int, dtype: Any = float64) -> ndarray:
        return _from_numpy(np.asarray(self._rng.randn(*args), dtype=dtype))

    def rand(self, *args: int, dtype: Any = float64) -> ndarray:
        return _from_numpy(np.asarray(self._rng.rand(*args), dtype=dtype))

    def normal(self, loc: float = 0.0, scale: float = 1.0, size: Any = None, dtype: Any = float64) -> ndarray:
        return _from_numpy(np.asarray(self._rng.normal(loc=loc, scale=scale, size=size), dtype=dtype))

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Any = None, dtype: Any = float64) -> ndarray:
        return _from_numpy(np.asarray(self._rng.uniform(low=low, high=high, size=size), dtype=dtype))

    def choice(self, a: Any, size: Any = None, replace: bool = True, p: Any = None) -> ndarray:
        return _from_numpy(np.asarray(self._rng.choice(_unwrap(a), size=size, replace=replace, p=_unwrap(p))))

    def default_rng(self, seed: Any = None) -> Generator:
        return Generator(seed)


random = _RandomModule()


# ---------------------------------------------------------------------------
# Memory pool & CUDA stubs
# ---------------------------------------------------------------------------

class _MemoryPool:
    def free_all_blocks(self) -> None:
        return None

    def used_bytes(self) -> int:
        return 0

    def total_bytes(self) -> int:
        return 0


_DEFAULT_POOL = _MemoryPool()
_DEFAULT_PINNED_POOL = _MemoryPool()


def get_default_memory_pool() -> _MemoryPool:
    return _DEFAULT_POOL


def get_default_pinned_memory_pool() -> _MemoryPool:
    return _DEFAULT_PINNED_POOL


class _Stream:
    def synchronize(self) -> None:
        return None


class _StreamClass:
    null = _Stream()


class _Device:
    def __init__(self, device: int = 0) -> None:
        self.id = device

    def __enter__(self) -> "_Device":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def synchronize(self) -> None:
        return None


class _CudaMemoryModule:
    class OutOfMemoryError(MemoryError):
        pass


class _CudaModule:
    Stream = _StreamClass
    Device = _Device
    memory = _CudaMemoryModule


cuda = _CudaModule()
