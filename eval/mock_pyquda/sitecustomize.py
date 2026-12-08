"""Bootstrap for mock PyQUDA: virtual .lime visibility (opt-in) & per-rank write-ownership audit.

- Always preserves unpatched filesystem primitives (`_ORIG_ISFILE`, `_ORIG_EXISTS`, `_ORIG_OPEN`)
  so gauge I/O checks real files on disk before virtual fallbacks and honors
  `MOCK_PYQUDA_VIRTUAL_LIME=0`.
- When `MOCK_PYQUDA_VIRTUAL_LIME=1`, returns True from exists/isfile for authorized
  ensemble gauge paths only.
- When `MOCK_PYQUDA_AUDIT_PATH` is set (grader mode), records every file opened for
  writing/appending/creating by this rank (excluding evaluator-internal dirs) so the
  grader can verify exact rank-0 writer ownership even in a shared working directory.
"""
from __future__ import annotations

import atexit
import builtins
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, List, Set

_ORIG_EXISTS = os.path.exists
_ORIG_ISFILE = os.path.isfile
_ORIG_PATH_EXISTS = Path.exists
_ORIG_PATH_IS_FILE = Path.is_file
_ORIG_OPEN = builtins.open
_ORIG_IO_OPEN = io.open
_ORIG_OS_OPEN = os.open
_ORIG_OS_RENAME = os.rename
_ORIG_OS_REPLACE = os.replace
_ORIG_OS_LINK = os.link
_ORIG_OS_SYMLINK = os.symlink
_ORIG_PATH_RENAME = Path.rename
_ORIG_PATH_REPLACE = Path.replace
_ORIG_PATH_SYMLINK_TO = Path.symlink_to
_ORIG_PATH_LINK_TO = getattr(Path, "link_to", None)
_ORIG_PATH_HARDLINK_TO = getattr(Path, "hardlink_to", None)

RECORDED_WRITTEN_FILES: List[str] = []
_RECORDED_SET: Set[str] = set()


def _internal_dir_prefixes() -> List[str]:
    prefixes: List[str] = []
    for var in (
        "MOCK_PYQUDA_IPC_DIR",
        "MOCK_PYQUDA_SOLVE_CACHE_DIR",
        "MOCK_PYQUDA_SOLVE_CACHE_RO_DIR",
        "MOCK_PYQUDA_INTERNAL_DIR",
    ):
        val = os.environ.get(var, "").strip()
        if val:
            prefixes.append(os.path.realpath(val))
    audit_p = os.environ.get("MOCK_PYQUDA_AUDIT_PATH", "").strip()
    if audit_p:
        prefixes.append(os.path.realpath(os.path.dirname(audit_p)))
    return prefixes


def _record_write_target(file_arg: Any) -> None:
    if isinstance(file_arg, int):
        return
    try:
        raw_path = os.fspath(file_arg)
    except TypeError:
        return
    if isinstance(raw_path, bytes):
        try:
            raw_path = raw_path.decode("utf-8", errors="replace")
        except Exception:
            return
    if not raw_path or raw_path == os.devnull:
        return
    try:
        resolved = os.path.realpath(os.path.abspath(raw_path))
    except Exception:
        resolved = str(raw_path)
    for pref in _internal_dir_prefixes():
        if resolved == pref or resolved.startswith(pref + os.sep):
            return
    if resolved not in _RECORDED_SET:
        _RECORDED_SET.add(resolved)
        RECORDED_WRITTEN_FILES.append(resolved)


def _mode_is_write(mode: Any) -> bool:
    if not isinstance(mode, str):
        return False
    return any(ch in mode for ch in ("w", "a", "x", "+"))


if os.environ.get("MOCK_PYQUDA_AUDIT_PATH", "").strip():

    def _audited_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        eff_mode = kwargs.get("mode", mode)
        if _mode_is_write(eff_mode):
            _record_write_target(file)
        return _ORIG_OPEN(file, mode, *args, **kwargs)

    def _audited_io_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        eff_mode = kwargs.get("mode", mode)
        if _mode_is_write(eff_mode):
            _record_write_target(file)
        return _ORIG_IO_OPEN(file, mode, *args, **kwargs)

    _WRITE_OS_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def _audited_os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & _WRITE_OS_FLAGS:
            _record_write_target(path)
        return _ORIG_OS_OPEN(path, flags, *args, **kwargs)

    def _audited_os_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        _record_write_target(dst)
        return _ORIG_OS_RENAME(src, dst, *args, **kwargs)

    def _audited_os_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        _record_write_target(dst)
        return _ORIG_OS_REPLACE(src, dst, *args, **kwargs)

    def _audited_os_link(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        _record_write_target(dst)
        return _ORIG_OS_LINK(src, dst, *args, **kwargs)

    def _audited_os_symlink(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        _record_write_target(dst)
        return _ORIG_OS_SYMLINK(src, dst, *args, **kwargs)

    def _audited_path_rename(self: Path, target: Any) -> Any:
        _record_write_target(target)
        return _ORIG_PATH_RENAME(self, target)

    def _audited_path_replace(self: Path, target: Any) -> Any:
        _record_write_target(target)
        return _ORIG_PATH_REPLACE(self, target)

    def _audited_path_symlink_to(self: Path, target: Any, target_is_directory: bool = False) -> Any:
        _record_write_target(self)
        return _ORIG_PATH_SYMLINK_TO(self, target, target_is_directory=target_is_directory)

    _audited_open.__wrapped__ = _ORIG_OPEN  # type: ignore[attr-defined]
    _audited_io_open.__wrapped__ = _ORIG_IO_OPEN  # type: ignore[attr-defined]
    _audited_os_open.__wrapped__ = _ORIG_OS_OPEN  # type: ignore[attr-defined]
    _audited_os_rename.__wrapped__ = _ORIG_OS_RENAME  # type: ignore[attr-defined]
    _audited_os_replace.__wrapped__ = _ORIG_OS_REPLACE  # type: ignore[attr-defined]
    _audited_os_link.__wrapped__ = _ORIG_OS_LINK  # type: ignore[attr-defined]
    _audited_os_symlink.__wrapped__ = _ORIG_OS_SYMLINK  # type: ignore[attr-defined]
    _audited_path_rename.__wrapped__ = _ORIG_PATH_RENAME  # type: ignore[attr-defined]
    _audited_path_replace.__wrapped__ = _ORIG_PATH_REPLACE  # type: ignore[attr-defined]
    _audited_path_symlink_to.__wrapped__ = _ORIG_PATH_SYMLINK_TO  # type: ignore[attr-defined]
    builtins.open = _audited_open  # type: ignore[assignment]
    io.open = _audited_io_open  # type: ignore[assignment]
    os.open = _audited_os_open  # type: ignore[assignment]
    os.rename = _audited_os_rename  # type: ignore[assignment]
    os.replace = _audited_os_replace  # type: ignore[assignment]
    os.link = _audited_os_link  # type: ignore[assignment]
    os.symlink = _audited_os_symlink  # type: ignore[assignment]
    Path.rename = _audited_path_rename  # type: ignore[assignment]
    Path.replace = _audited_path_replace  # type: ignore[assignment]
    Path.symlink_to = _audited_path_symlink_to  # type: ignore[assignment]
    if _ORIG_PATH_LINK_TO is not None:
        def _audited_path_link_to(self: Path, target: Any) -> Any:
            _record_write_target(target)
            return _ORIG_PATH_LINK_TO(self, target)
        _audited_path_link_to.__wrapped__ = _ORIG_PATH_LINK_TO  # type: ignore[attr-defined]
        Path.link_to = _audited_path_link_to  # type: ignore[assignment]
    if _ORIG_PATH_HARDLINK_TO is not None:
        def _audited_path_hardlink_to(self: Path, target: Any) -> Any:
            _record_write_target(self)
            return _ORIG_PATH_HARDLINK_TO(self, target)
        _audited_path_hardlink_to.__wrapped__ = _ORIG_PATH_HARDLINK_TO  # type: ignore[attr-defined]
        Path.hardlink_to = _audited_path_hardlink_to  # type: ignore[assignment]

    def _flush_minimal_audit_if_needed() -> None:
        audit_p = os.environ.get("MOCK_PYQUDA_AUDIT_PATH", "").strip()
        if not audit_p:
            return
        # If _state.STATE was imported, let STATE.flush_audit() write the full payload
        # (which also merges RECORDED_WRITTEN_FILES). Otherwise write a minimal audit file.
        if "_state" in sys.modules:
            return
        try:
            p = Path(audit_p)
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "rank": int(os.environ.get("MOCK_PYQUDA_RANK", "0")),
                "size": int(os.environ.get("MOCK_PYQUDA_SIZE", "1")),
                "grid_size": None,
                "init_latt_size": None,
                "latt_sizes": [],
                "point_sources": [],
                "gauge_paths": [],
                "written_files": list(RECORDED_WRITTEN_FILES),
            }
            tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
            with _ORIG_OPEN(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload))
            os.replace(tmp, p)
        except Exception:
            pass

    atexit.register(_flush_minimal_audit_if_needed)


if os.environ.get("MOCK_PYQUDA_VIRTUAL_LIME") == "1":
    from _physics import is_valid_virtual_gauge_path

    def _patched_exists(path: object) -> bool:
        if _ORIG_EXISTS(path):
            return True
        return is_valid_virtual_gauge_path(path)  # type: ignore[arg-type]

    def _patched_isfile(path: object) -> bool:
        if _ORIG_ISFILE(path):
            return True
        return is_valid_virtual_gauge_path(path)  # type: ignore[arg-type]

    def _patched_path_exists(self: Path, **kwargs: object) -> bool:
        if _ORIG_PATH_EXISTS(self, **kwargs):
            return True
        return is_valid_virtual_gauge_path(str(self))

    def _patched_path_is_file(self: Path, **kwargs: object) -> bool:
        if _ORIG_PATH_IS_FILE(self, **kwargs):
            return True
        return is_valid_virtual_gauge_path(str(self))

    _patched_exists.__wrapped__ = _ORIG_EXISTS  # type: ignore[attr-defined]
    _patched_isfile.__wrapped__ = _ORIG_ISFILE  # type: ignore[attr-defined]
    _patched_path_exists.__wrapped__ = _ORIG_PATH_EXISTS  # type: ignore[attr-defined]
    _patched_path_is_file.__wrapped__ = _ORIG_PATH_IS_FILE  # type: ignore[attr-defined]

    os.path.exists = _patched_exists  # type: ignore[assignment]
    os.path.isfile = _patched_isfile  # type: ignore[assignment]
    Path.exists = _patched_path_exists  # type: ignore[assignment]
    Path.is_file = _patched_path_is_file  # type: ignore[assignment]
