"""Mock pyquda_comm package with real IPC MPI collectives and distinct init flags."""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence

import numpy as np

from _state import STATE

_LOGGER = logging.getLogger("pyquda_mock")


def initGrid(
    grid_map: str = "default",
    grid_size: Optional[Sequence[int]] = None,
    latt_size: Optional[Sequence[int]] = None,
    evenodd: bool = True,
) -> None:
    STATE.init_grid(grid_size=grid_size, latt_size=latt_size, grid_map=grid_map)


def initDevice(
    backend: str = "cupy",
    backend_target: str = "cuda",
    device: int = -1,
    enable_mps: bool = False,
) -> None:
    STATE.init_device(backend=backend, backend_target=backend_target, device=device)


def isGridInitialized() -> bool:
    return STATE.grid_initialized


def isDeviceInitialized() -> bool:
    return STATE.device_initialized


def getMPIRank() -> int:
    return STATE.mpi_rank


def getMPISize() -> int:
    return STATE.mpi_size


def getGridSize() -> List[int]:
    return list(STATE.grid_size)


def getGridCoord() -> List[int]:
    return list(STATE.grid_coord)


def getGridMap() -> str:
    return STATE.grid_map


def getArrayBackend() -> str:
    return STATE.backend


def getArrayBackendTarget() -> str:
    return STATE.backend_target


def getArrayDevice() -> int:
    return STATE.device


def getLogger() -> logging.Logger:
    return _LOGGER


def setLoggerLevel(level: str) -> None:
    _LOGGER.setLevel(getattr(logging, str(level).upper(), logging.INFO))


def getSublatticeSize(latt_size: Sequence[int], force_even: bool = True) -> List[int]:
    return [int(L) // int(g) for L, g in zip(latt_size, STATE.grid_size)]


def _reduce_objects(vals: List[Any], op: Any) -> Any:
    if not vals:
        return None
    op_name = "sum" if op is None else str(op).lower()
    if hasattr(op, "__name__"):
        op_name = str(op.__name__).lower()
    if "sum" in op_name or op is sum:
        acc = vals[0]
        for v in vals[1:]:
            acc = acc + v
        return acc
    if "prod" in op_name:
        acc = vals[0]
        for v in vals[1:]:
            acc = acc * v
        return acc
    if "max" in op_name or op is max:
        if isinstance(vals[0], np.ndarray):
            return np.max(np.stack(vals, axis=0), axis=0)
        return max(vals)
    if "min" in op_name or op is min:
        if isinstance(vals[0], np.ndarray):
            return np.min(np.stack(vals, axis=0), axis=0)
        return min(vals)
    if callable(op):
        acc = vals[0]
        for v in vals[1:]:
            acc = op(acc, v)
        return acc
    raise ValueError(f"Unsupported MPI allreduce op: {op!r}")


class _MockMPIComm:
    def Get_rank(self) -> int:
        return STATE.mpi_rank

    def Get_size(self) -> int:
        return STATE.mpi_size

    def Barrier(self) -> None:
        STATE.allgather_arrays({"barrier": np.array([STATE.mpi_rank], dtype=np.int32)})

    def bcast(self, obj: Any, root: int = 0) -> Any:
        return STATE.bcast_object(obj, root=root)

    def allgather(self, sendobj: Any) -> List[Any]:
        return STATE.allgather_objects(sendobj)

    def allreduce(self, sendobj: Any, op: Any = None) -> Any:
        gathered = STATE.allgather_objects(sendobj)
        return _reduce_objects(gathered, op)


def getMPIComm() -> _MockMPIComm:
    return _MockMPIComm()
