"""Global state, virtual MPI IPC (with immediate cleanup), and audit/context locks for mock PyQUDA."""
from __future__ import annotations

import atexit
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _prod(seq: Sequence[int]) -> int:
    out = 1
    for v in seq:
        out *= int(v)
    return out


class EmulatorState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.initialized: bool = False
        self.quda_initialized: bool = False
        self.grid_initialized: bool = False
        self.device_initialized: bool = False

        self.mpi_rank: int = int(os.environ.get("MOCK_PYQUDA_RANK", "0"))
        self.mpi_size: int = int(os.environ.get("MOCK_PYQUDA_SIZE", "1"))
        self.ipc_dir: Optional[Path] = (
            Path(os.environ["MOCK_PYQUDA_IPC_DIR"])
            if os.environ.get("MOCK_PYQUDA_IPC_DIR")
            else None
        )
        self.ipc_timeout: float = float(os.environ.get("MOCK_PYQUDA_IPC_TIMEOUT", "120.0"))
        self._ipc_seq: int = 0
        self._aborted: bool = False

        self.backend: str = "cupy"
        self.backend_target: str = "cuda"
        self.device: int = 0
        self.grid_map: str = "default"
        self.grid_size: List[int] = [1, 1, 1, self.mpi_size]
        self.grid_coord: List[int] = self._coord_from_rank(self.mpi_rank, self.grid_size)
        self.latt_size: Optional[List[int]] = None
        self.resource_path: str = ""

        # Active GPU/QUDA gauge context lock: enforces mutual exclusion between
        # dirac.useGauge(...) and gauge.use(), and forbids gatherLattice inside them.
        self.active_gauge_context: Optional[str] = None

        # Unified canonical emulated spatial dimensions (used identically for gauge links,
        # Wilson loops, plaquettes, covDev, and Dirac inversions).
        # Default 6,6,6 divides 24, 36, 48 evenly and keeps R=1..4 Wilson loops non-wrapping!
        # Small physical lattices (<= target) run with ZERO spatial reduction.
        env_spatial = os.environ.get("MOCK_PYQUDA_SPATIAL_SHAPE", "6,6,6")
        parts = [int(x.strip()) for x in env_spatial.split(",") if x.strip()]
        if len(parts) != 3:
            parts = [6, 6, 6]
        self.target_spatial: Tuple[int, int, int] = (parts[0], parts[1], parts[2])

        # Split read-only shared solve cache vs writable local cache
        cache_ro_env = os.environ.get("MOCK_PYQUDA_SOLVE_CACHE_RO_DIR", "").strip()
        self.solve_cache_ro_dir: Optional[Path] = Path(cache_ro_env) if cache_ro_env else None
        cache_env = os.environ.get("MOCK_PYQUDA_SOLVE_CACHE_DIR", "").strip()
        self.solve_cache_dir: Optional[Path] = Path(cache_env) if cache_env else None
        if self.solve_cache_dir is not None:
            self.solve_cache_dir.mkdir(parents=True, exist_ok=True)

        # Optional per-rank audit telemetry output for grader physical-parameter verification
        audit_env = os.environ.get("MOCK_PYQUDA_AUDIT_PATH", "").strip()
        self.audit_path: Optional[Path] = Path(audit_env) if audit_env else None
        self.audit_latt_sizes: List[List[int]] = []
        self.audit_point_sources: List[List[int]] = []
        self.audit_gauge_paths: List[str] = []
        self.audit_derived_gauges: Dict[str, List[str]] = {}

    def record_audit_latt_size(self, latt_size: Sequence[int]) -> None:
        entry = [int(v) for v in latt_size]
        if entry not in self.audit_latt_sizes:
            self.audit_latt_sizes.append(entry)

    def record_audit_point_source(self, t_srce: Sequence[int]) -> None:
        entry = [int(v) for v in t_srce]
        if entry not in self.audit_point_sources:
            self.audit_point_sources.append(entry)

    def record_audit_gauge_path(self, path: str) -> None:
        s = str(path)
        if s not in self.audit_gauge_paths:
            self.audit_gauge_paths.append(s)

    def record_audit_derived_gauge(self, path: str, origins: Sequence[str]) -> None:
        origin_list = [str(o) for o in origins if o]
        raw = str(path)
        self.audit_derived_gauges[raw] = origin_list
        try:
            resolved = os.path.realpath(os.path.abspath(raw))
            self.audit_derived_gauges[resolved] = origin_list
        except Exception:
            pass

    def flush_audit(self) -> None:
        if self.audit_path is None:
            return
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            written_files: List[str] = []
            sc = sys.modules.get("sitecustomize")
            if sc is not None and hasattr(sc, "RECORDED_WRITTEN_FILES"):
                written_files = list(getattr(sc, "RECORDED_WRITTEN_FILES"))
            payload = {
                "rank": self.mpi_rank,
                "size": self.mpi_size,
                "grid_size": self.grid_size,
                "init_latt_size": self.latt_size,
                "latt_sizes": self.audit_latt_sizes,
                "point_sources": self.audit_point_sources,
                "gauge_paths": self.audit_gauge_paths,
                "derived_gauges": self.audit_derived_gauges,
                "written_files": written_files,
            }
            tmp = self.audit_path.with_name(f"{self.audit_path.name}.{os.getpid()}.tmp")
            raw_open = getattr(open, "__wrapped__", open)
            with raw_open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload))
            os.replace(tmp, self.audit_path)
        except Exception:
            pass

    @staticmethod
    def _coord_from_rank(rank: int, grid_size: Sequence[int]) -> List[int]:
        gx, gy, gz, gt = [int(v) for v in grid_size]
        rem = rank
        cx = rem % gx
        rem //= gx
        cy = rem % gy
        rem //= gy
        cz = rem % gz
        rem //= gz
        ct = rem % gt
        return [cx, cy, cz, ct]

    @staticmethod
    def _rank_from_coord(coord: Sequence[int], grid_size: Sequence[int]) -> int:
        gx, gy, gz, _gt = [int(v) for v in grid_size]
        cx, cy, cz, ct = [int(v) for v in coord]
        return ((ct * gz + cz) * gy + cy) * gx + cx

    def emulated_spatial_for(self, global_latt_size: Sequence[int]) -> Tuple[int, int, int]:
        """Choose canonical spatial global dims (Lx_e, Ly_e, Lz_e) dividing global dims evenly.

        Guarantees:
        - When L_glob <= target: returns exact L_glob (zero spatial reduction!).
        - Always divisible by 2 * g (even local sublattice for even-odd layout) AND
          always divides L_glob evenly so Wilson-loop tiling is exact and unified with fermions!
        """
        gx, gy, gz, _gt = [int(v) for v in self.grid_size]
        lx_glob = int(global_latt_size[0])
        if lx_glob % gx != 0 or (lx_glob // gx) % 2 != 0:
            raise ValueError(
                f"Local Lx={lx_glob // gx} (global Lx={lx_glob}, grid_x={gx}) must be even "
                "for PyQUDA even-odd checkerboard layout."
            )
        out: List[int] = []
        for axis_i, (L_glob_raw, g, target) in enumerate(
            zip(global_latt_size[:3], (gx, gy, gz), self.target_spatial)
        ):
            L_glob = int(L_glob_raw)
            if L_glob % g != 0:
                raise ValueError(
                    f"Global extent {L_glob} on axis {axis_i} is not divisible by grid {g}"
                )
            min_dim = 2 * g
            if L_glob <= int(target) or L_glob <= min_dim:
                if axis_i == 0 and (L_glob // g) % 2 != 0:
                    raise ValueError(
                        f"Local Lx={L_glob // g} must be even for PyQUDA checkerboard layout"
                    )
                out.append(L_glob)
                continue
            valid_divisors = [
                d for d in range(min_dim, L_glob + 1, min_dim)
                if L_glob % d == 0
            ]
            if not valid_divisors:
                out.append(L_glob)
                continue
            if int(target) in valid_divisors:
                out.append(int(target))
            else:
                best = min(valid_divisors, key=lambda d: (abs(d - int(target)), 0 if d <= int(target) else 1))
                out.append(best)
        return (out[0], out[1], out[2])

    def init_grid(
        self,
        grid_size: Optional[Sequence[int]] = None,
        latt_size: Optional[Sequence[int]] = None,
        grid_map: str = "default",
    ) -> None:
        self.mpi_rank = int(os.environ.get("MOCK_PYQUDA_RANK", str(self.mpi_rank)))
        self.mpi_size = int(os.environ.get("MOCK_PYQUDA_SIZE", str(self.mpi_size)))
        if os.environ.get("MOCK_PYQUDA_IPC_DIR"):
            self.ipc_dir = Path(os.environ["MOCK_PYQUDA_IPC_DIR"])

        if grid_size is None:
            grid = [1, 1, 1, self.mpi_size]
        else:
            grid = [int(v) for v in grid_size]
            if len(grid) != 4:
                raise ValueError(f"grid_size must have length 4, got {grid}")
            if any(v <= 0 for v in grid):
                raise ValueError(f"grid_size entries must be positive, got {grid}")
            if _prod(grid) != self.mpi_size:
                raise ValueError(
                    f"Grid size {grid} must matches MPI size {self.mpi_size}"
                )

        if latt_size is not None:
            lsize = [int(v) for v in latt_size]
            if len(lsize) != 4:
                raise ValueError(f"latt_size must have length 4, got {lsize}")
            for d, (L, g) in enumerate(zip(lsize, grid)):
                if L <= 0 or L % g != 0:
                    raise ValueError(
                        f"Lattice size {lsize} is not divisible by grid size {grid} along axis {d}"
                    )
            if (lsize[0] // grid[0]) % 2 != 0:
                raise ValueError(
                    f"Local Lx={lsize[0] // grid[0]} (latt_size={lsize}, grid_size={grid}) must be even "
                    "for PyQUDA checkerboard layout."
                )
            self.latt_size = lsize
            self.record_audit_latt_size(lsize)

        self.grid_size = grid
        self.grid_coord = self._coord_from_rank(self.mpi_rank, grid)
        self.grid_map = grid_map
        self.grid_initialized = True

    def init_device(
        self,
        backend: str = "cupy",
        backend_target: str = "cuda",
        device: int = -1,
    ) -> None:
        self.backend = backend
        self.backend_target = backend_target
        self.device = 0 if device < 0 else int(device)
        self.device_initialized = True

    def init(
        self,
        grid_size: Optional[Sequence[int]] = None,
        latt_size: Optional[Sequence[int]] = None,
        grid_map: str = "default",
        backend: str = "cupy",
        backend_target: str = "cuda",
        init_quda: bool = True,
        resource_path: str = "",
        **kwargs: Any,
    ) -> None:
        self.init_grid(grid_size=grid_size, latt_size=latt_size, grid_map=grid_map)
        self.init_device(backend=backend, backend_target=backend_target)
        self.resource_path = str(resource_path)
        self.quda_initialized = bool(init_quda)
        self.initialized = True

    def enter_gauge_context(self, name: str) -> None:
        if self.active_gauge_context is not None:
            raise RuntimeError(
                f"Cannot enter {name} while {self.active_gauge_context} is active; "
                "PyQUDA gauge contexts are mutually exclusive."
            )
        self.active_gauge_context = name

    def exit_gauge_context(self, name: str) -> None:
        if self.active_gauge_context == name:
            self.active_gauge_context = None

    def assert_outside_gauge_context(self, op_name: str) -> None:
        if self.active_gauge_context is not None:
            raise RuntimeError(
                f"{op_name} cannot be called inside active {self.active_gauge_context} context"
            )

    # ------------------------------------------------------------------
    # Multi-rank atomic-file IPC with immediate post-consumption cleanup
    # ------------------------------------------------------------------
    def signal_abort(self, reason: str = "rank failure") -> None:
        if self._aborted or self.ipc_dir is None or self.mpi_size <= 1:
            return
        self._aborted = True
        try:
            self.ipc_dir.mkdir(parents=True, exist_ok=True)
            abort_file = self.ipc_dir / "ABORT"
            tmp = self.ipc_dir / f"ABORT.{self.mpi_rank}.{os.getpid()}.tmp"
            tmp.write_text(f"rank={self.mpi_rank}: {reason}\n", encoding="utf-8")
            os.replace(tmp, abort_file)
        except Exception:
            pass

    def _check_abort(self) -> None:
        if self.ipc_dir is not None and (self.ipc_dir / "ABORT").exists():
            msg = ""
            try:
                msg = (self.ipc_dir / "ABORT").read_text(encoding="utf-8").strip()
            except Exception:
                pass
            raise RuntimeError(f"Peer MPI rank aborted: {msg}")

    def _write_npz_atomic(self, target: Path, arrays: Dict[str, np.ndarray]) -> None:
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, target)

    def _write_bytes_atomic(self, target: Path, payload: bytes) -> None:
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, target)

    def _wait_for_file(self, path: Path, desc: str) -> None:
        deadline = time.monotonic() + self.ipc_timeout
        while not path.exists():
            self._check_abort()
            if time.monotonic() > deadline:
                self.signal_abort(f"IPC timeout waiting for {desc}")
                raise TimeoutError(
                    f"MPI collective timeout ({self.ipc_timeout}s) on rank {self.mpi_rank} "
                    f"waiting for {desc} (possible MPI deadlock)"
                )
            time.sleep(0.002)

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass

    def gather_arrays(
        self, arrays: Dict[str, np.ndarray], root: int = 0
    ) -> Optional[List[Dict[str, np.ndarray]]]:
        """Gather named numpy arrays from all ranks onto `root` with immediate cleanup."""
        if self.mpi_size <= 1 or self.ipc_dir is None:
            return [arrays] if self.mpi_rank == root else None

        seq = self._ipc_seq
        self._ipc_seq += 1
        self.ipc_dir.mkdir(parents=True, exist_ok=True)

        my_file = self.ipc_dir / f"gather_{seq}_r{self.mpi_rank}.npz"
        self._write_npz_atomic(my_file, arrays)

        if self.mpi_rank == root:
            results: List[Dict[str, np.ndarray]] = []
            rank_files: List[Path] = []
            for r in range(self.mpi_size):
                rf = self.ipc_dir / f"gather_{seq}_r{r}.npz"
                self._wait_for_file(rf, f"gather seq={seq} rank={r}")
                with np.load(rf, allow_pickle=False) as data:
                    results.append({k: np.array(data[k]) for k in data.files})
                rank_files.append(rf)
            # Release gather payloads immediately after consumption!
            for rf in rank_files:
                self._safe_unlink(rf)
            done_file = self.ipc_dir / f"gather_{seq}_done"
            self._write_bytes_atomic(done_file, b"ok")
            # Wait for non-root peers to acknowledge so gather_{seq}_done never accumulates
            for r in range(self.mpi_size):
                if r == root:
                    continue
                ack_f = self.ipc_dir / f"gather_{seq}_ack_r{r}"
                self._wait_for_file(ack_f, f"gather seq={seq} ack rank={r}")
                self._safe_unlink(ack_f)
            self._safe_unlink(done_file)
            return results
        else:
            done_file = self.ipc_dir / f"gather_{seq}_done"
            self._wait_for_file(done_file, f"gather seq={seq} root={root} done")
            ack_f = self.ipc_dir / f"gather_{seq}_ack_r{self.mpi_rank}"
            self._write_bytes_atomic(ack_f, b"1")
            return None

    def bcast_arrays(
        self, arrays: Optional[Dict[str, np.ndarray]], root: int = 0
    ) -> Dict[str, np.ndarray]:
        """Broadcast named numpy arrays from `root` to all ranks with immediate cleanup."""
        if self.mpi_size <= 1 or self.ipc_dir is None:
            assert arrays is not None
            return arrays

        seq = self._ipc_seq
        self._ipc_seq += 1
        self.ipc_dir.mkdir(parents=True, exist_ok=True)

        bcast_file = self.ipc_dir / f"bcast_{seq}.npz"
        if self.mpi_rank == root:
            assert arrays is not None
            self._write_npz_atomic(bcast_file, arrays)
            # Wait for all peers to ack consumption before deleting payload
            for r in range(self.mpi_size):
                if r == root:
                    continue
                ack_f = self.ipc_dir / f"bcast_{seq}_ack_r{r}"
                self._wait_for_file(ack_f, f"bcast seq={seq} ack rank={r}")
                self._safe_unlink(ack_f)
            self._safe_unlink(bcast_file)
            return {k: np.array(v) for k, v in arrays.items()}
        else:
            self._wait_for_file(bcast_file, f"bcast seq={seq} from root={root}")
            with np.load(bcast_file, allow_pickle=False) as data:
                out = {k: np.array(data[k]) for k in data.files}
            ack_f = self.ipc_dir / f"bcast_{seq}_ack_r{self.mpi_rank}"
            self._write_bytes_atomic(ack_f, b"1")
            return out

    def allgather_arrays(
        self, arrays: Dict[str, np.ndarray]
    ) -> List[Dict[str, np.ndarray]]:
        """Allgather named numpy arrays across all ranks with immediate cleanup."""
        if self.mpi_size <= 1 or self.ipc_dir is None:
            return [arrays]

        seq = self._ipc_seq
        self._ipc_seq += 1
        self.ipc_dir.mkdir(parents=True, exist_ok=True)

        my_file = self.ipc_dir / f"allgather_{seq}_r{self.mpi_rank}.npz"
        self._write_npz_atomic(my_file, arrays)

        results: List[Dict[str, np.ndarray]] = []
        for r in range(self.mpi_size):
            rf = self.ipc_dir / f"allgather_{seq}_r{r}.npz"
            self._wait_for_file(rf, f"allgather seq={seq} rank={r}")
            with np.load(rf, allow_pickle=False) as data:
                results.append({k: np.array(data[k]) for k in data.files})

        # Ack read completion so rank 0 can clean up immediately
        ack_f = self.ipc_dir / f"allgather_{seq}_ack_r{self.mpi_rank}"
        self._write_bytes_atomic(ack_f, b"1")
        if self.mpi_rank == 0:
            for r in range(self.mpi_size):
                af = self.ipc_dir / f"allgather_{seq}_ack_r{r}"
                self._wait_for_file(af, f"allgather seq={seq} ack rank={r}")
            for r in range(self.mpi_size):
                self._safe_unlink(self.ipc_dir / f"allgather_{seq}_r{r}.npz")
                self._safe_unlink(self.ipc_dir / f"allgather_{seq}_ack_r{r}")
        return results

    def bcast_object(self, obj: Any, root: int = 0) -> Any:
        """Broadcast arbitrary picklable Python object from `root` to all ranks."""
        if self.mpi_size <= 1 or self.ipc_dir is None:
            return obj

        seq = self._ipc_seq
        self._ipc_seq += 1
        self.ipc_dir.mkdir(parents=True, exist_ok=True)

        bcast_file = self.ipc_dir / f"bcast_obj_{seq}.pkl"
        if self.mpi_rank == root:
            self._write_bytes_atomic(bcast_file, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
            for r in range(self.mpi_size):
                if r == root:
                    continue
                ack_f = self.ipc_dir / f"bcast_obj_{seq}_ack_r{r}"
                self._wait_for_file(ack_f, f"bcast_obj seq={seq} ack rank={r}")
                self._safe_unlink(ack_f)
            self._safe_unlink(bcast_file)
            return obj
        else:
            self._wait_for_file(bcast_file, f"bcast_obj seq={seq} from root={root}")
            out = pickle.loads(bcast_file.read_bytes())
            self._write_bytes_atomic(self.ipc_dir / f"bcast_obj_{seq}_ack_r{self.mpi_rank}", b"1")
            return out

    def allgather_objects(self, obj: Any) -> List[Any]:
        """Allgather arbitrary picklable Python objects across all ranks."""
        if self.mpi_size <= 1 or self.ipc_dir is None:
            return [obj]

        seq = self._ipc_seq
        self._ipc_seq += 1
        self.ipc_dir.mkdir(parents=True, exist_ok=True)

        my_file = self.ipc_dir / f"allgather_obj_{seq}_r{self.mpi_rank}.pkl"
        self._write_bytes_atomic(my_file, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

        results: List[Any] = []
        for r in range(self.mpi_size):
            rf = self.ipc_dir / f"allgather_obj_{seq}_r{r}.pkl"
            self._wait_for_file(rf, f"allgather_obj seq={seq} rank={r}")
            results.append(pickle.loads(rf.read_bytes()))

        self._write_bytes_atomic(self.ipc_dir / f"allgather_obj_{seq}_ack_r{self.mpi_rank}", b"1")
        if self.mpi_rank == 0:
            for r in range(self.mpi_size):
                af = self.ipc_dir / f"allgather_obj_{seq}_ack_r{r}"
                self._wait_for_file(af, f"allgather_obj seq={seq} ack rank={r}")
            for r in range(self.mpi_size):
                self._safe_unlink(self.ipc_dir / f"allgather_obj_{seq}_r{r}.pkl")
                self._safe_unlink(self.ipc_dir / f"allgather_obj_{seq}_ack_r{r}")
        return results


STATE = EmulatorState()


# Install exception hook so peer MPI ranks never hang if one rank crashes.
_ORIG_EXCEPTHOOK = sys.excepthook


def _mpi_excepthook(exc_type: Any, exc_value: Any, exc_tb: Any) -> None:
    STATE.flush_audit()
    STATE.signal_abort(f"{exc_type.__name__}: {exc_value}")
    _ORIG_EXCEPTHOOK(exc_type, exc_value, exc_tb)


sys.excepthook = _mpi_excepthook


def _on_exit() -> None:
    STATE.flush_audit()


atexit.register(_on_exit)
