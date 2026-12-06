from __future__ import annotations

"""Minimal pre-execution check: nonempty, parseable and compilable Python.

Scientific methods, input handling and output implementation are reviewed by
Executor critique and tested through execution, not inferred from source tokens.
"""
import ast
from typing import Any


def analyze_script_static(source: str, *, script_name: str = "analyze.py") -> dict[str, Any]:
    errors = []
    if not isinstance(source, str) or not source.strip():
        errors.append(f"{script_name} is empty")
    else:
        try:
            ast.parse(source, filename=script_name)
            compile(source, script_name, "exec")
        except (SyntaxError, ValueError) as exc:
            errors.append(
                f"{script_name}:{getattr(exc, 'lineno', 0) or 0} syntax/compile error: "
                f"{getattr(exc, 'msg', str(exc))}"
            )
    return {"ok": not errors, "errors": errors, "warnings": []}
