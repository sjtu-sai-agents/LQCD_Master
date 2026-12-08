"""Pure-stdlib YAML loader with automatic PyYAML delegation when installed.

Supports the YAML 1.1 subset used by LQCD ensemble presets and cluster config
files (nested mappings, block lists, flow lists/mappings, quoted/unquoted
scalars, booleans including yes/no/on/off matching PyYAML, nulls, ints, floats,
and comments). Rejects tabs in indentation, multi-document streams, and
unconsumed/malformed trailing lines to stay strictly consistent with PyYAML.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    import yaml as _pyyaml  # type: ignore
except ImportError:
    _pyyaml = None


def safe_load(text: str) -> Any:
    """Parse a single YAML document into Python objects."""
    if _pyyaml is not None:
        return _pyyaml.safe_load(text)
    return _fallback_safe_load(text)


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file and return a dict (empty dict if missing or empty)."""
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    data = safe_load(raw)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


# ---------------------------------------------------------------------------
# Pure-stdlib YAML subset parser (strictly aligned with PyYAML safe_load)
# ---------------------------------------------------------------------------

_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)$"
)
_TRUE_TOKENS = frozenset({"true", "True", "TRUE", "yes", "Yes", "YES", "on", "On", "ON"})
_FALSE_TOKENS = frozenset({"false", "False", "FALSE", "no", "No", "NO", "off", "Off", "OFF"})
_NULL_TOKENS = frozenset({"null", "Null", "NULL", "~"})


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in text:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if in_double and ch == "\\":
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
                cur.append(ch)
            elif ch in "]}":
                depth -= 1
                cur.append(ch)
            elif ch == sep and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        else:
            cur.append(ch)
    if depth != 0 or in_single or in_double:
        raise ValueError(f"Unbalanced brackets or quotes in YAML flow collection: {text!r}")
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_key_value(content: str) -> tuple[str, str] | None:
    """Split 'key: value' on the first unquoted colon followed by whitespace or EOL."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for idx, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == ":" and depth == 0:
                if idx + 1 == len(content) or content[idx + 1].isspace():
                    key = content[:idx].strip()
                    val = content[idx + 1 :].strip()
                    return key, val
    return None


def _parse_scalar(token: str) -> Any:
    s = token.strip()
    if not s:
        return None
    if s in _NULL_TOKENS:
        return None
    if s in _TRUE_TOKENS:
        return True
    if s in _FALSE_TOKENS:
        return False
    if s.startswith('"'):
        if len(s) < 2 or not s.endswith('"'):
            raise ValueError(f"Unclosed double-quoted YAML scalar: {s!r}")
        return json.loads(s)
    if s.startswith("'"):
        if len(s) < 2 or not s.endswith("'"):
            raise ValueError(f"Unclosed single-quoted YAML scalar: {s!r}")
        return s[1:-1].replace("''", "'")
    if s.startswith("["):
        if not s.endswith("]"):
            raise ValueError(f"Unclosed YAML flow sequence: {s!r}")
        inner = s[1:-1].strip()
        if not inner:
            return []
        # _split_top_level already consumes at most ONE legal trailing comma;
        # any remaining empty entry (e.g. `[1,,2]`, `[1,,]`, `[,]`) is malformed!
        parts = _split_top_level(inner, ",")
        if any(not p.strip() for p in parts):
            raise ValueError(f"Malformed YAML flow sequence (empty element): {s!r}")
        return [_parse_scalar(item) for item in parts]
    if s.startswith("{"):
        if not s.endswith("}"):
            raise ValueError(f"Unclosed YAML flow mapping: {s!r}")
        inner = s[1:-1].strip()
        if not inner:
            return {}
        parts = _split_top_level(inner, ",")
        if any(not p.strip() for p in parts):
            raise ValueError(f"Malformed YAML flow mapping (empty element): {s!r}")
        out: dict[str, Any] = {}
        for item in parts:
            kv = _split_key_value(item)
            if kv is None:
                raise ValueError(f"Invalid flow mapping entry: {item!r}")
            k_raw, v_raw = kv
            k = _parse_scalar(k_raw)
            out[str(k)] = _parse_scalar(v_raw)
        return out
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


def _prepare_lines(text: str) -> list[tuple[int, str]]:
    prepared: list[tuple[int, str]] = []
    seen_content = False
    seen_doc_start = False
    seen_doc_end = False
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        cleaned = _strip_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        # Reject leading tabs BEFORE stripping spaces (matches PyYAML scanner error!)
        ws_prefix_len = len(cleaned) - len(cleaned.lstrip(" \t"))
        if "\t" in cleaned[:ws_prefix_len]:
            raise ValueError(f"YAML line {lineno}: tabs are not allowed in indentation.")

        stripped = cleaned.strip()
        if stripped == "---":
            if seen_content or seen_doc_start or seen_doc_end:
                raise ValueError(
                    f"YAML line {lineno}: multiple YAML documents in one stream are not supported by safe_load."
                )
            seen_doc_start = True
            continue
        if stripped == "...":
            seen_doc_end = True
            continue
        if seen_doc_end:
            raise ValueError(
                f"YAML line {lineno}: unexpected content after document end marker '...'."
            )

        indent = len(cleaned) - len(cleaned.lstrip(" "))
        prepared.append((indent, cleaned[indent:]))
        seen_content = True
    return prepared


def _parse_block(lines: list[tuple[int, str]], pos: int, min_indent: int) -> tuple[Any, int]:
    if pos >= len(lines):
        return None, pos
    indent, content = lines[pos]
    if indent < min_indent:
        return None, pos
    if content == "-" or content.startswith("- "):
        return _parse_list(lines, pos, indent)
    if _split_key_value(content) is not None:
        return _parse_dict(lines, pos, indent)
    return _parse_scalar(content), pos + 1


def _parse_list(lines: list[tuple[int, str]], pos: int, base_indent: int) -> tuple[list[Any], int]:
    items: list[Any] = []
    while pos < len(lines):
        indent, content = lines[pos]
        if indent < base_indent:
            break
        if indent > base_indent:
            raise ValueError(f"Unexpected indentation in YAML list near: {content!r}")
        if not (content == "-" or content.startswith("- ")):
            break
        rest = content[1:].strip()
        pos += 1
        if not rest:
            if pos < len(lines) and lines[pos][0] > base_indent:
                val, pos = _parse_block(lines, pos, lines[pos][0])
                items.append(val)
            else:
                items.append(None)
        else:
            kv = _split_key_value(rest)
            if kv is not None:
                item_indent = base_indent + 2
                k_raw, v_raw = kv
                key = str(_parse_scalar(k_raw))
                entry: dict[str, Any] = {}
                if v_raw:
                    entry[key] = _parse_scalar(v_raw)
                elif pos < len(lines) and lines[pos][0] > item_indent:
                    entry[key], pos = _parse_block(lines, pos, lines[pos][0])
                else:
                    entry[key] = None
                while pos < len(lines) and lines[pos][0] >= item_indent:
                    sub_indent, sub_content = lines[pos]
                    if sub_indent != item_indent:
                        break
                    sub_kv = _split_key_value(sub_content)
                    if sub_kv is None:
                        break
                    sk_raw, sv_raw = sub_kv
                    skey = str(_parse_scalar(sk_raw))
                    pos += 1
                    if sv_raw:
                        entry[skey] = _parse_scalar(sv_raw)
                    elif pos < len(lines) and lines[pos][0] > item_indent:
                        entry[skey], pos = _parse_block(lines, pos, lines[pos][0])
                    else:
                        entry[skey] = None
                items.append(entry)
            else:
                items.append(_parse_scalar(rest))
    return items, pos


def _parse_dict(lines: list[tuple[int, str]], pos: int, base_indent: int) -> tuple[dict[str, Any], int]:
    mapping: dict[str, Any] = {}
    while pos < len(lines):
        indent, content = lines[pos]
        if indent < base_indent:
            break
        if indent > base_indent:
            raise ValueError(f"Unexpected indentation in YAML mapping near: {content!r}")
        kv = _split_key_value(content)
        if kv is None:
            raise ValueError(f"Malformed YAML mapping line (expected 'key: value'): {content!r}")
        k_raw, v_raw = kv
        key = str(_parse_scalar(k_raw))
        pos += 1
        if v_raw:
            mapping[key] = _parse_scalar(v_raw)
        elif pos < len(lines) and lines[pos][0] > base_indent:
            val, pos = _parse_block(lines, pos, lines[pos][0])
            mapping[key] = val
        elif pos < len(lines) and lines[pos][0] == base_indent and (
            lines[pos][1] == "-" or lines[pos][1].startswith("- ")
        ):
            val, pos = _parse_list(lines, pos, base_indent)
            mapping[key] = val
        else:
            mapping[key] = None
    return mapping, pos


def _fallback_safe_load(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped[0] in "[{":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    lines = _prepare_lines(text)
    if not lines:
        return None
    value, next_pos = _parse_block(lines, 0, lines[0][0])
    if next_pos != len(lines):
        raise ValueError(
            f"Unconsumed trailing YAML content near: {lines[next_pos][1]!r}"
        )
    return value
