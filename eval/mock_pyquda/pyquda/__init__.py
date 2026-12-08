"""Mock top-level pyquda package."""
from __future__ import annotations

from typing import Any, Optional, Sequence

from _state import STATE
from pyquda_comm import (
    getArrayBackend,
    getArrayBackendTarget,
    getArrayDevice,
    getGridCoord,
    getGridMap,
    getGridSize,
    getLogger,
    getMPIComm,
    getMPIRank,
    getMPISize,
    getSublatticeSize,
    initDevice,
    initGrid,
    isDeviceInitialized,
    isGridInitialized,
    setLoggerLevel,
)


def init(
    grid_size: Optional[Sequence[int]] = None,
    latt_size: Optional[Sequence[int]] = None,
    grid_map: str = "default",
    backend: str = "cupy",
    backend_target: str = "cuda",
    init_quda: bool = True,
    use_malloc_quda: bool = False,
    *,
    resource_path: str = "",
    **kwargs: Any,
) -> None:
    STATE.init(
        grid_size=grid_size,
        latt_size=latt_size,
        grid_map=grid_map,
        backend=backend,
        backend_target=backend_target,
        init_quda=init_quda,
        resource_path=resource_path,
        **kwargs,
    )


def isQUDAInitialized() -> bool:
    return STATE.quda_initialized


__all__ = [
    "init",
    "initGrid",
    "initDevice",
    "isGridInitialized",
    "isDeviceInitialized",
    "isQUDAInitialized",
    "getMPIRank",
    "getMPISize",
    "getMPIComm",
    "getGridSize",
    "getGridCoord",
    "getGridMap",
    "getArrayBackend",
    "getArrayBackendTarget",
    "getArrayDevice",
    "getLogger",
    "setLoggerLevel",
    "getSublatticeSize",
]
