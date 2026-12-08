"""LIME binary gauge configuration header probe.

Inspects ILDG / Chroma QIO / SciDAC `.lime` files without loading large binary
gauge link payloads into memory. Strictly validates declared record lengths and
padding against actual file size so truncated headers/records are rejected, and
leaves `recommended_reader` unspecified (`None`) for unknown LIME formats.
"""

from __future__ import annotations

import os
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .presets import validate_workspace_root

_LIME_MAGIC = 0x456789AB
_LIME_HEADER_SIZE = 144
_MAX_TEXT_READ_BYTES = 65536
_PREVIEW_BYTES = 256
_MAX_SCAN_RECORDS = 1_000_000


def _detect_format_from_record_type(record_type: str) -> str | None:
    lower = record_type.strip().lower()
    if lower == "ildg" or lower.startswith("ildg-"):
        return "ildg"
    if (
        lower in {"scidac", "qio"}
        or lower.startswith("scidac-")
        or lower.startswith("qio-")
        or lower.startswith("usqcd-")
    ):
        return "chroma_qio"
    return None


def _extract_geometry_from_xml_tree(root: ET.Element) -> list[int] | None:
    for elem in root.iter():
        tag = elem.tag.split("}", 1)[-1].lower()
        text = (elem.text or "").strip()
        if tag in {"dims", "nrow"} and text:
            nums = [int(x) for x in re.findall(r"-?\d+", text)]
            if len(nums) == 4:
                return nums
    values: dict[str, int] = {}
    for elem in root.iter():
        tag = elem.tag.split("}", 1)[-1].lower()
        text = (elem.text or "").strip()
        if tag in {"lx", "ly", "lz", "lt"} and re.fullmatch(r"-?\d+", text):
            values[tag] = int(text)
    if all(key in values for key in ("lx", "ly", "lz", "lt")):
        return [values["lx"], values["ly"], values["lz"], values["lt"]]
    return None


def _extract_geometry_by_regex(text: str) -> list[int] | None:
    dims_match = re.search(
        r"<(?:dims|nrow)>\s*([0-9\s]+)\s*</(?:dims|nrow)>",
        text,
        flags=re.IGNORECASE,
    )
    if dims_match:
        nums = [int(x) for x in re.findall(r"\d+", dims_match.group(1))]
        if len(nums) == 4:
            return nums
    tags: dict[str, int] = {}
    for key in ("lx", "ly", "lz", "lt"):
        match = re.search(rf"<{key}>\s*(\d+)\s*</{key}>", text, flags=re.IGNORECASE)
        if match:
            tags[key] = int(match.group(1))
    if all(key in tags for key in ("lx", "ly", "lz", "lt")):
        return [tags["lx"], tags["ly"], tags["lz"], tags["lt"]]
    return None


def _extract_geometry_from_payload(payload: bytes) -> list[int] | None:
    text = payload.decode("utf-8", errors="ignore").strip().rstrip("\x00").strip()
    if not text or "<" not in text:
        return None
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return _extract_geometry_by_regex(text)
    dims = _extract_geometry_from_xml_tree(root)
    if dims:
        return dims
    return _extract_geometry_by_regex(text)


def probe_gauge_header(
    path: str,
    *,
    max_records: int = 64,
    workspace_root: str | None = None,
) -> dict[str, Any]:
    """Probe a LIME gauge configuration header and return format, geometry, and record previews."""
    if not path or not str(path).strip():
        return {"ok": False, "error": "no_path_provided"}

    raw_path = Path(os.path.expanduser(str(path).strip()))
    try:
        ws_path = validate_workspace_root(workspace_root)
    except ValueError as exc:
        return {"ok": False, "path": str(path), "error_code": "invalid_workspace_root", "error": str(exc)}
    if not raw_path.is_absolute():
        if ws_path is not None:
            file_path = (ws_path / raw_path).resolve()
        else:
            file_path = raw_path.resolve()
    else:
        file_path = raw_path.resolve()

    if not file_path.exists() or not file_path.is_file():
        return {"ok": False, "path": str(file_path), "error_code": "file_not_found", "error": "file_not_found"}

    records: list[dict[str, Any]] = []
    total_records = 0
    geometry: list[int] | None = None
    detected_format: str | None = None

    try:
        file_size = file_path.stat().st_size
        with file_path.open("rb") as f:
            rec_idx = 0
            while True:
                header_start = f.tell()
                header = f.read(_LIME_HEADER_SIZE)
                if len(header) == 0:
                    # Clean EOF at record boundary
                    break
                if rec_idx >= _MAX_SCAN_RECORDS:
                    return {
                        "ok": False,
                        "path": str(file_path),
                        "error_code": "too_many_lime_records",
                        "error": f"Exceeded maximum LIME record scan ceiling ({_MAX_SCAN_RECORDS}).",
                    }
                if len(header) < _LIME_HEADER_SIZE:
                    return {
                        "ok": False,
                        "path": str(file_path),
                        "error_code": "truncated_lime_header",
                        "error": (
                            f"truncated_lime_header: record {rec_idx} at offset {header_start} "
                            f"has only {len(header)} of {_LIME_HEADER_SIZE} header bytes."
                        ),
                    }
                magic, version, flags, data_length, type_bytes = struct.unpack(
                    ">IHHQ128s", header
                )
                if magic != _LIME_MAGIC:
                    return {
                        "ok": False,
                        "path": str(file_path),
                        "error_code": "not_lime_magic",
                        "error": f"not_lime_magic:{hex(magic)}",
                    }
                record_type = type_bytes.split(b"\x00", 1)[0].decode(
                    "ascii", errors="ignore"
                )
                pad = (-data_length) % 8
                payload_start = f.tell()
                expected_end = payload_start + data_length + pad
                if expected_end > file_size:
                    return {
                        "ok": False,
                        "path": str(file_path),
                        "error_code": "truncated_lime_record",
                        "error": (
                            f"truncated_lime_record: record {rec_idx} ({record_type!r}) declares "
                            f"{data_length} payload + {pad} pad bytes ending at {expected_end}, "
                            f"exceeding file size {file_size}."
                        ),
                    }

                need_preview = len(records) < max_records
                need_meta = (not geometry) or (not detected_format)
                if data_length <= _MAX_TEXT_READ_BYTES and (need_preview or need_meta):
                    data = f.read(data_length)
                    if len(data) != data_length:
                        return {
                            "ok": False,
                            "path": str(file_path),
                            "error_code": "truncated_lime_payload",
                            "error": f"truncated_lime_payload: expected {data_length} bytes, read {len(data)}.",
                        }
                    if pad:
                        pad_bytes = f.read(pad)
                        if len(pad_bytes) != pad:
                            return {
                                "ok": False,
                                "path": str(file_path),
                                "error_code": "truncated_lime_padding",
                                "error": f"truncated_lime_padding: expected {pad} pad bytes, read {len(pad_bytes)}.",
                            }
                    preview_bytes = data[:_PREVIEW_BYTES]
                else:
                    # Skip large binary payloads (or records past max_records preview cap) in O(1)
                    # after verifying declared payload + padding bounds against file_size!
                    if need_preview:
                        preview_len = min(_PREVIEW_BYTES, data_length)
                        preview_bytes = f.read(preview_len)
                        if len(preview_bytes) != preview_len:
                            return {
                                "ok": False,
                                "path": str(file_path),
                                "error_code": "truncated_lime_payload",
                                "error": f"truncated_lime_payload: expected preview {preview_len} bytes, read {len(preview_bytes)}.",
                            }
                    else:
                        preview_bytes = b""
                    f.seek(expected_end, os.SEEK_SET)
                    data = b""

                total_records += 1
                if need_preview:
                    preview_text = (
                        preview_bytes.decode("utf-8", errors="ignore")
                        .replace("\x00", "")
                        .strip()
                    )
                    records.append(
                        {
                            "type": record_type,
                            "version": version,
                            "flags": flags,
                            "length": data_length,
                            "preview": preview_text,
                        }
                    )
                fmt = _detect_format_from_record_type(record_type)
                if fmt and not detected_format:
                    detected_format = fmt
                if data and not geometry:
                    parsed = _extract_geometry_from_payload(data)
                    if parsed:
                        geometry = parsed
                rec_idx += 1
    except OSError as exc:
        return {"ok": False, "path": str(file_path), "error": f"read_failed:{exc}"}

    if total_records == 0:
        return {"ok": False, "path": str(file_path), "error": "empty_lime_file"}

    if detected_format == "ildg":
        recommended_reader: str | None = "io.readILDGGauge"
    elif detected_format == "chroma_qio":
        recommended_reader = "io.readChromaQIOGauge"
    else:
        recommended_reader = None

    return {
        "ok": True,
        "path": str(file_path),
        "container": "lime",
        "format": detected_format or "unknown",
        "recommended_reader": recommended_reader,
        "geometry": geometry,
        "total_records": total_records,
        "records": records,
    }
