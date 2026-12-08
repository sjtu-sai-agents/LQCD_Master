#!/usr/bin/env python3
"""Lightweight Codex PostToolUse hook for LQCD Master static verification.

Fast-path (<20ms): exits 0 silently with no heavy imports whenever the tool
call did not write or edit a PyQUDA (.py) or Slurm (.sh) script.

When an LQCD script is written or modified, imports ``lqcd_tools.static_check``
from the sibling plugin package and emits ``hookSpecificOutput.additionalContext``
listing static errors so Codex can fix them immediately. If the internal
verifier itself fails on a relevant edited LQCD file, emits a single concise
diagnostic while remaining non-blocking (exit 0).
"""

from __future__ import annotations

import json
import os
import sys

_PY_MARKERS = (
    "pyquda",
    "pyquda_utils",
    "pyquda_comm",
    "pyquda_plugins",
    "LatticeInfo",
    "readChromaQIOGauge",
    "getClover",
    "gatherLattice",
    "stoutSmear",
    "covDev",
    "sequential12",
    "source12",
)

_SH_MARKERS = (
    "#SBATCH",
    "sbatch",
    "mpirun",
    "srun",
    "QUDA_PATH",
    "submit_test",
    "submit_full",
)

_SHELL_WRITE_FAST_HINTS = (
    ">",
    "tee",
    "cp",
    "mv",
    "install",
    "sed",
    "perl",
)

_STATEMENT_SEPARATORS = frozenset({";", "&&", "||", "&", "\n"})
_STDOUT_REDIRECT_OPS = frozenset({">", ">>", ">|", "1>", "1>>", "1>|", "&>", "&>>"})
_IGNORED_REDIRECT_OPS = frozenset(
    {
        "2>",
        "2>>",
        "2>|",
        ">&",
        "1>&",
        "2>&",
        "<",
        "<<",
        "<<-",
        "<<<",
        "<&",
        "0<",
        "0<<",
        "0<<-",
        "0<<<",
        "0<&",
    }
)

_THREE_CHAR_OPS = ("<<-", "<<<", "&>>")
_TWO_CHAR_OPS = ("&&", "||", ";;", ">>", ">|", ">&", "&>", "<<", "<&", "<>")
_ONE_CHAR_OPS = frozenset({";", "|", "&", ">", "<", "(", ")"})
_FD_REDIR_OPS = (">>", ">|", ">&", "<<-", "<<<", "<<", "<&", "<>", ">", "<")

_MAX_FILE_BYTES = 512 * 1024
_MAX_ERRORS = 12
_MAX_CONTEXT_CHARS = 2000


def _has_unresolved_shell_syntax(path_str: str) -> bool:
    return any(ch in path_str for ch in ("$", "`", "*", "?", "\n", "\r"))


def _is_target_script_name(path_str: str) -> bool:
    lower = path_str.lower()
    return lower.endswith(".py") or lower.endswith(".sh")


def _resolve_effective_cwd(payload: dict, tool_input: object) -> "Path":
    from pathlib import Path

    event_cwd = Path(os.path.expanduser(str(payload.get("cwd") or os.getcwd())))
    try:
        event_cwd = event_cwd.resolve()
    except Exception:
        pass

    if isinstance(tool_input, dict):
        for key in ("workdir", "cwd", "working_directory"):
            val = tool_input.get(key)
            if isinstance(val, str) and val.strip():
                wd = Path(os.path.expanduser(val.strip()))
                if not wd.is_absolute():
                    wd = event_cwd / wd
                try:
                    return wd.resolve()
                except Exception:
                    return wd
    return event_cwd


def _tokenize_shell(cmd: str) -> list[tuple[str, bool]] | None:
    """Quote- and operator-aware POSIX shell tokenizer with inline heredoc handling.

    Returns a list of ``(text, is_operator)`` pairs, or ``None`` if the shell
    command has unclosed quotes (in which case callers skip the command).

    Key guarantees:
    - Quoted strings never produce ``is_operator=True`` tokens (so ``echo '>' f.py``
      and ``echo '<<EOF'`` are never mistaken for redirections or heredocs).
    - Separate operators like ``;`` followed by ``\\n`` stay distinct tokens.
    - Unquoted ``#`` comments stop BEFORE ``\\n`` so statement separation is
      preserved across lines.
    - Heredoc bodies are skipped ONLY when ``<<`` / ``<<-`` appears as an
      unquoted operator, starting after the line's terminating newline.
    """
    src = cmd.replace("\r\n", "\n").replace("\r", "\n")
    n = len(src)
    i = 0
    tokens: list[tuple[str, bool]] = []
    pending_heredocs: list[tuple[str, bool]] = []
    expect_heredoc_strip_tabs: bool | None = None

    def consume_heredocs(pos: int) -> int:
        while pending_heredocs and pos < n:
            delim, strip_tabs = pending_heredocs.pop(0)
            while pos < n:
                nl = src.find("\n", pos)
                if nl == -1:
                    line = src[pos:]
                    pos = n
                else:
                    line = src[pos:nl]
                    pos = nl + 1
                candidate = line.lstrip("\t") if strip_tabs else line
                if candidate == delim:
                    break
        return pos

    while i < n:
        ch = src[i]

        # Horizontal whitespace
        if ch in (" ", "\t"):
            i += 1
            continue

        # Backslash-newline line continuation
        if ch == "\\" and i + 1 < n and src[i + 1] == "\n":
            i += 2
            continue

        # Unquoted comment at token boundary: skip up to (NOT including) '\n'
        if ch == "#":
            while i < n and src[i] != "\n":
                i += 1
            continue

        # Unquoted newline operator -> also consumes any heredocs declared on this line
        if ch == "\n":
            tokens.append(("\n", True))
            expect_heredoc_strip_tabs = None
            i += 1
            if pending_heredocs:
                i = consume_heredocs(i)
            continue

        # POSIX IO_NUMBER-prefixed redirection (e.g. 1>, 2>, 3>/dev/null, 10<in) with no space
        if ch.isdigit():
            fd_end = i
            while fd_end < n and src[fd_end].isdigit():
                fd_end += 1
            if fd_end < n and src[fd_end] in (">", "<"):
                matched_fd: str | None = None
                for op in _FD_REDIR_OPS:
                    if src.startswith(op, fd_end):
                        matched_fd = src[i:fd_end] + op
                        break
                if matched_fd is not None:
                    tokens.append((matched_fd, True))
                    expect_heredoc_strip_tabs = (
                        matched_fd.endswith("<<-")
                        if matched_fd.endswith(("<<", "<<-"))
                        else None
                    )
                    i += len(matched_fd)
                    continue

        # Standard 3-char, 2-char, and 1-char shell operators
        matched_op: str | None = None
        for op in _THREE_CHAR_OPS:
            if src.startswith(op, i):
                matched_op = op
                break
        if matched_op is None:
            for op in _TWO_CHAR_OPS:
                if src.startswith(op, i):
                    matched_op = op
                    break
        if matched_op is None and ch in _ONE_CHAR_OPS:
            matched_op = ch

        if matched_op is not None:
            tokens.append((matched_op, True))
            if matched_op in ("<<", "<<-"):
                expect_heredoc_strip_tabs = matched_op == "<<-"
            else:
                expect_heredoc_strip_tabs = None
            i += len(matched_op)
            continue

        # Word token (may combine unquoted spans, single-quoted, double-quoted, escapes)
        buf: list[str] = []
        while i < n:
            c = src[i]
            if c in (" ", "\t", "\n") or c in _ONE_CHAR_OPS:
                break
            if c == "'":
                i += 1
                end = src.find("'", i)
                if end == -1:
                    return None
                buf.append(src[i:end])
                i = end + 1
            elif c == '"':
                i += 1
                while i < n and src[i] != '"':
                    if src[i] == "\\" and i + 1 < n:
                        nxt = src[i + 1]
                        if nxt == "\n":
                            i += 2
                            continue
                        if nxt in ('"', "\\", "$", "`"):
                            buf.append(nxt)
                        else:
                            buf.append("\\" + nxt)
                        i += 2
                        continue
                    buf.append(src[i])
                    i += 1
                if i >= n:
                    return None
                i += 1
            elif c == "\\":
                if i + 1 < n:
                    if src[i + 1] == "\n":
                        i += 2
                        continue
                    buf.append(src[i + 1])
                    i += 2
                else:
                    buf.append("\\")
                    i += 1
            elif c == "$" and i + 1 < n and src[i + 1] == "(":
                # Keep $(...) command substitution together inside this word so
                # `_has_unresolved_shell_syntax` safely filters it out.
                depth = 1
                buf.append("$(")
                i += 2
                while i < n and depth > 0:
                    sc = src[i]
                    if sc == "(":
                        depth += 1
                    elif sc == ")":
                        depth -= 1
                    buf.append(sc)
                    i += 1
            else:
                buf.append(c)
                i += 1

        word = "".join(buf)
        if expect_heredoc_strip_tabs is not None:
            pending_heredocs.append((word, expect_heredoc_strip_tabs))
            expect_heredoc_strip_tabs = None
        tokens.append((word, False))

    return tokens


def _extract_apply_patch_paths(
    tool_input: object, tool_response: object
) -> list[str]:
    patch_text = ""
    if isinstance(tool_input, str):
        patch_text = tool_input
    elif isinstance(tool_input, dict):
        for key in ("command", "input", "patch", "patchText", "diff", "raw", "cmd"):
            val = tool_input.get(key)
            if isinstance(val, str) and val:
                patch_text = val
                break

    paths: list[str] = []
    if patch_text and (".py" in patch_text or ".sh" in patch_text):
        current_update_idx: int | None = None
        for line in patch_text.splitlines():
            if line.startswith("*** Add File: "):
                candidate = line[len("*** Add File: ") :].strip()
                if candidate:
                    paths.append(candidate)
                current_update_idx = None
            elif line.startswith("*** Update File: "):
                candidate = line[len("*** Update File: ") :].strip()
                if candidate:
                    paths.append(candidate)
                    current_update_idx = len(paths) - 1
                else:
                    current_update_idx = None
            elif line.startswith("*** Move to: "):
                candidate = line[len("*** Move to: ") :].strip()
                if candidate:
                    if current_update_idx is not None:
                        paths[current_update_idx] = candidate
                    else:
                        paths.append(candidate)
                current_update_idx = None
            elif line.startswith("*** Delete File: "):
                deleted = line[len("*** Delete File: ") :].strip()
                paths = [p for p in paths if p != deleted]
                current_update_idx = None
            elif line.startswith("*** "):
                current_update_idx = None
        return [p for p in paths if _is_target_script_name(p)]

    if isinstance(tool_response, str) and (
        ".py" in tool_response or ".sh" in tool_response
    ):
        for line in tool_response.splitlines():
            s = line.strip()
            if len(s) > 2 and s[0] in ("A", "M", "U") and s[1] == " ":
                candidate = s[2:].strip()
                if _is_target_script_name(candidate):
                    paths.append(candidate)
            elif s.startswith("R ") and " -> " in s:
                candidate = s.split(" -> ", 1)[1].strip()
                if _is_target_script_name(candidate):
                    paths.append(candidate)
    return paths


def _extract_response_changed_files(tool_response: object) -> list[str]:
    if not isinstance(tool_response, dict):
        return []
    found: list[str] = []
    for key in ("changed_files", "modified_files", "written_files", "updated_files"):
        val = tool_response.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and _is_target_script_name(item):
                    found.append(item)
    return found


def _extract_shell_written_paths(
    cmd: str, base_dir: "Path"
) -> list[tuple["Path | None", str]]:
    """Parse supported shell forms and return (effective_dir, raw_path) targets."""
    from pathlib import Path

    if not cmd or (".py" not in cmd and ".sh" not in cmd):
        return []
    if not any(hint in cmd for hint in _SHELL_WRITE_FAST_HINTS):
        return []

    tokens = _tokenize_shell(cmd)
    if not tokens:
        return []

    results: list[tuple[Path | None, str]] = []
    cur_dir: Path | None = base_dir
    dir_stack: list[Path | None] = []

    def record(raw_target: str) -> None:
        if not raw_target or raw_target == "/dev/null":
            return
        if _has_unresolved_shell_syntax(raw_target):
            return
        if not _is_target_script_name(raw_target):
            return
        if os.path.isabs(os.path.expanduser(raw_target)):
            results.append((base_dir, raw_target))
        elif cur_dir is not None:
            results.append((cur_dir, raw_target))

    def process_stage(stage_tokens: list[tuple[str, bool]]) -> None:
        nonlocal cur_dir
        if not stage_tokens:
            return

        # Handle unquoted subshell grouping "(" / ")"
        while stage_tokens and stage_tokens[0] == ("(", True):
            dir_stack.append(cur_dir)
            stage_tokens = stage_tokens[1:]
        pop_after = 0
        while stage_tokens and stage_tokens[-1] == (")", True):
            pop_after += 1
            stage_tokens = stage_tokens[:-1]

        argv: list[str] = []
        i = 0
        n = len(stage_tokens)
        while i < n:
            tok, is_op = stage_tokens[i]
            if is_op and tok in _STDOUT_REDIRECT_OPS:
                if i + 1 < n:
                    nxt, nxt_is_op = stage_tokens[i + 1]
                    if not nxt_is_op:
                        record(nxt)
                        i += 2
                        continue
                i += 1
                continue
            if is_op and (
                tok in _IGNORED_REDIRECT_OPS
                or tok.lstrip("0123456789") in _FD_REDIR_OPS
            ):
                if i + 1 < n and not stage_tokens[i + 1][1]:
                    i += 2
                else:
                    i += 1
                continue
            if is_op:
                # Ignore other stray operators inside a stage
                i += 1
                continue
            argv.append(tok)
            i += 1

        # Strip leading environment assignments (VAR=val) and benign wrappers.
        idx = 0
        while idx < len(argv):
            t = argv[idx]
            if "=" in t and not t.startswith("=") and t.split("=", 1)[0].isidentifier():
                idx += 1
                continue
            if t in ("command", "builtin"):
                idx += 1
                continue
            if t == "env":
                idx += 1
                while idx < len(argv) and (
                    argv[idx].startswith("-")
                    or ("=" in argv[idx] and argv[idx].split("=", 1)[0].isidentifier())
                ):
                    idx += 1
                continue
            break
        argv = argv[idx:]
        if not argv:
            for _ in range(pop_after):
                if dir_stack:
                    cur_dir = dir_stack.pop()
            return

        cmd_name = os.path.basename(argv[0])
        args = argv[1:]

        if cmd_name == "cd":
            target_dir = None
            j = 0
            while j < len(args):
                if args[j] == "--":
                    if j + 1 < len(args):
                        target_dir = args[j + 1]
                    break
                if args[j].startswith("-") and args[j] != "-":
                    j += 1
                    continue
                target_dir = args[j]
                break
            if target_dir is None:
                cur_dir = Path.home().resolve()
            elif target_dir == "-" or _has_unresolved_shell_syntax(target_dir):
                cur_dir = None
            else:
                expanded = Path(os.path.expanduser(target_dir))
                if expanded.is_absolute():
                    cur_dir = expanded.resolve()
                elif cur_dir is not None:
                    cur_dir = (cur_dir / expanded).resolve()
                else:
                    cur_dir = None

        elif cmd_name == "tee":
            stop_opts = False
            for a in args:
                if not stop_opts and a == "--":
                    stop_opts = True
                    continue
                if not stop_opts and a.startswith("-") and a != "-":
                    continue
                if a != "-":
                    record(a)

        elif cmd_name in ("cp", "mv", "install"):
            target_dir_opt: str | None = None
            positional: list[str] = []
            stop_opts = False
            takes_val = {"-t", "--target-directory", "-S", "--suffix", "-m", "-o", "-g"}
            j = 0
            while j < len(args):
                a = args[j]
                if not stop_opts and a == "--":
                    stop_opts = True
                    j += 1
                    continue
                if not stop_opts and a.startswith("--target-directory="):
                    target_dir_opt = a.split("=", 1)[1]
                    j += 1
                    continue
                if not stop_opts and a in ("-t", "--target-directory"):
                    if j + 1 < len(args):
                        target_dir_opt = args[j + 1]
                    j += 2
                    continue
                if not stop_opts and a in takes_val:
                    j += 2
                    continue
                if not stop_opts and a.startswith("-") and a != "-":
                    j += 1
                    continue
                positional.append(a)
                j += 1

            if target_dir_opt is not None:
                if not _has_unresolved_shell_syntax(target_dir_opt):
                    for src in positional:
                        if _is_target_script_name(src):
                            record(os.path.join(target_dir_opt, os.path.basename(src)))
            elif len(positional) >= 2:
                srcs, dst = positional[:-1], positional[-1]
                if not _has_unresolved_shell_syntax(dst):
                    dst_is_dir = dst.endswith("/")
                    if not dst_is_dir and cur_dir is not None:
                        dst_path = Path(os.path.expanduser(dst))
                        if not dst_path.is_absolute():
                            dst_path = cur_dir / dst_path
                        dst_is_dir = dst_path.is_dir()
                    if dst_is_dir:
                        for src in srcs:
                            if _is_target_script_name(src):
                                record(os.path.join(dst, os.path.basename(src)))
                    else:
                        record(dst)

        elif cmd_name in ("sed", "perl"):
            in_place = False
            has_script_opt = False
            positional = []
            stop_opts = False
            j = 0
            while j < len(args):
                a = args[j]
                if not stop_opts and a == "--":
                    stop_opts = True
                    j += 1
                    continue
                if not stop_opts and a.startswith("-") and a != "-":
                    if (
                        a == "--in-place"
                        or a.startswith("--in-place=")
                        or a == "-i"
                        or a.startswith("-i")
                    ):
                        in_place = True
                        # BSD sed `-i ''` takes a separate backup-extension argument
                        if (
                            cmd_name == "sed"
                            and a == "-i"
                            and j + 1 < len(args)
                            and (args[j + 1] == "" or args[j + 1].startswith("."))
                        ):
                            j += 2
                            continue
                    elif cmd_name == "perl" and not a.startswith("--") and "i" in a[1:]:
                        in_place = True
                    if a in ("-e", "-f", "-E", "--expression", "--file"):
                        has_script_opt = True
                        j += 2
                        continue
                    if a.startswith(("--expression=", "--file=")):
                        has_script_opt = True
                    elif cmd_name == "perl" and a in ("-I", "-M", "-m"):
                        j += 2
                        continue
                    j += 1
                    continue
                positional.append(a)
                j += 1

            if in_place:
                file_args = positional if has_script_opt else positional[1:]
                for farg in file_args:
                    record(farg)

        for _ in range(pop_after):
            if dir_stack:
                cur_dir = dir_stack.pop()

    # Split tokens into statements on unquoted (;, &&, ||, \n) and stages on unquoted (|)
    stmt: list[tuple[str, bool]] = []

    def flush_statement(stmt_tokens: list[tuple[str, bool]]) -> None:
        stage: list[tuple[str, bool]] = []
        for item in stmt_tokens:
            if item == ("|", True):
                process_stage(stage)
                stage = []
            else:
                stage.append(item)
        process_stage(stage)

    for tok, is_op in tokens:
        if is_op and tok in _STATEMENT_SEPARATORS:
            flush_statement(stmt)
            stmt = []
        else:
            stmt.append((tok, is_op))
    flush_statement(stmt)
    return results


def _extract_candidate_paths(
    tool_name: str,
    tool_input: object,
    tool_response: object = None,
    *,
    base_dir: "Path | None" = None,
) -> list[str]:
    """Extract raw candidate .py/.sh paths (relative to base_dir when applicable)."""
    name_l = tool_name.lower()

    if isinstance(tool_input, str):
        stripped = tool_input.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                tool_input = json.loads(stripped)
            except Exception:
                pass

    if "apply_patch" in name_l:
        return _extract_apply_patch_paths(tool_input, tool_response)

    if name_l in ("write", "edit", "multiedit", "write_file", "edit_file"):
        paths: list[str] = []
        if isinstance(tool_input, dict):
            for key in ("file_path", "path", "target_file"):
                val = tool_input.get(key)
                if isinstance(val, str) and _is_target_script_name(val):
                    paths.append(val)
            for list_key in ("edits", "files"):
                items = tool_input.get(list_key)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            for key in ("file_path", "path", "target_file"):
                                val = item.get(key)
                                if isinstance(val, str) and _is_target_script_name(val):
                                    paths.append(val)
        return paths

    if name_l in ("bash", "exec_command", "shell_command", "shell"):
        resp_paths = _extract_response_changed_files(tool_response)
        if resp_paths:
            return resp_paths
        cmd = ""
        if isinstance(tool_input, str):
            cmd = tool_input
        elif isinstance(tool_input, dict):
            for key in ("command", "cmd", "script"):
                val = tool_input.get(key)
                if isinstance(val, str) and val:
                    cmd = val
                    break
        if not cmd:
            return []
        from pathlib import Path

        eff_dir = base_dir if base_dir is not None else Path.cwd().resolve()
        extracted = _extract_shell_written_paths(cmd, eff_dir)
        out: list[str] = []
        for cand_dir, raw_p in extracted:
            p = Path(os.path.expanduser(raw_p))
            if not p.is_absolute() and cand_dir is not None:
                p = cand_dir / p
            out.append(str(p))
        return out

    return []


def _is_relevant_source(suffix: str, text: str) -> bool:
    if suffix == ".py":
        return any(marker in text for marker in _PY_MARKERS)
    if suffix == ".sh":
        if any(marker in text for marker in _SH_MARKERS):
            return True
        return "main.py" in text and "python" in text
    return False


def _collect_errors_from_report(report: object) -> list[str]:
    if not isinstance(report, dict):
        return []
    errors: list[str] = []
    seen: set[str] = set()
    for key in ("errors", "main_errors", "test_sh_errors", "full_sh_errors", "cross_errors"):
        vals = report.get(key)
        if isinstance(vals, list):
            for item in vals:
                text = str(item).strip()
                if text and text not in seen:
                    seen.add(text)
                    errors.append(text)
    return errors


def _run_static_check(
    plugin_root: "Path", target_path: "Path", text: str
) -> tuple[list[str], str | None]:
    """Run lqcd_tools.static_check on a relevant LQCD file.

    Returns ``(static_errors, internal_error_diagnostic)``.
    """
    plugin_root_str = str(plugin_root)
    if plugin_root_str not in sys.path:
        sys.path.insert(0, plugin_root_str)

    try:
        from lqcd_tools import static_check as sc
    except Exception as exc:
        return [], f"failed to import lqcd_tools.static_check ({type(exc).__name__}: {exc})"

    suffix = target_path.suffix.lower()

    if hasattr(sc, "verify_lqcd_script"):
        kwargs: dict[str, object] = {}
        if suffix == ".py":
            kwargs["main_program"] = text
        elif suffix == ".sh":
            if "full" in target_path.name.lower():
                kwargs["full_submit_script"] = text
            else:
                kwargs["test_submit_script"] = text
            sibling_main = target_path.parent / "main.py"
            try:
                if sibling_main.is_file() and sibling_main.stat().st_size <= _MAX_FILE_BYTES:
                    sibling_text = sibling_main.read_text(encoding="utf-8", errors="ignore")
                    if _is_relevant_source(".py", sibling_text):
                        kwargs["main_program"] = sibling_text
            except Exception:
                pass
        try:
            report = sc.verify_lqcd_script(**kwargs)
            errors = _collect_errors_from_report(report)
            if suffix == ".sh" and "main_program" in kwargs and isinstance(report, dict):
                main_errs = {
                    str(e).strip()
                    for e in (report.get("main_errors") or [])
                    if str(e).strip()
                }
                if main_errs:
                    return [e for e in errors if e not in main_errs], None
            return errors, None
        except Exception as exc:
            return [], f"verify_lqcd_script raised {type(exc).__name__}: {exc}"

    try:
        errors: list[str] = []
        ran_any = False
        if suffix == ".py":
            if hasattr(sc, "analyze_python_static"):
                ran_any = True
                errors.extend(_collect_errors_from_report(sc.analyze_python_static(text)))
            if hasattr(sc, "analyze_pyquda_usage"):
                ran_any = True
                errors.extend(_collect_errors_from_report(sc.analyze_pyquda_usage(text)))
        elif suffix == ".sh":
            if hasattr(sc, "analyze_shell_static"):
                ran_any = True
                errors.extend(
                    _collect_errors_from_report(
                        sc.analyze_shell_static(text, script_name=target_path.name)
                    )
                )
        if not ran_any:
            return [], "lqcd_tools.static_check exposes no supported verifier entry point"
        return list(dict.fromkeys(errors)), None
    except Exception as exc:
        return [], f"static checker fallback raised {type(exc).__name__}: {exc}"


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw or not raw.strip():
            return 0
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return 0

        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input")
        tool_response = payload.get("tool_response")

        # Ultra-fast exit before importing Path when tool cannot write scripts.
        name_l = tool_name.lower()
        if (
            "apply_patch" not in name_l
            and name_l
            not in (
                "write",
                "edit",
                "multiedit",
                "write_file",
                "edit_file",
                "bash",
                "exec_command",
                "shell_command",
                "shell",
            )
        ):
            return 0

        from pathlib import Path

        event_cwd = Path(os.path.expanduser(str(payload.get("cwd") or os.getcwd())))
        try:
            event_cwd = event_cwd.resolve()
        except Exception:
            pass
        effective_dir = _resolve_effective_cwd(payload, tool_input)

        raw_paths = _extract_candidate_paths(
            tool_name, tool_input, tool_response, base_dir=effective_dir
        )
        if not raw_paths:
            return 0

        plugin_root = Path(__file__).resolve().parent.parent

        checked_targets: list[tuple[Path, str]] = []
        seen_paths: set[Path] = set()
        for raw_p in raw_paths:
            if not raw_p or _has_unresolved_shell_syntax(raw_p):
                continue
            p = Path(os.path.expanduser(raw_p))
            if not p.is_absolute():
                p = effective_dir / p
            try:
                resolved = p.resolve()
            except Exception:
                continue
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)

            if resolved.suffix.lower() not in (".py", ".sh"):
                continue
            # Never run user-script checks against the plugin's own source or pytest files.
            try:
                resolved.relative_to(plugin_root)
                continue
            except ValueError:
                pass
            if any(part in (".git", "__pycache__", "mock_pyquda") for part in resolved.parts):
                continue
            if resolved.name.startswith("test_") or resolved.name in ("conftest.py", "setup.py"):
                continue
            if not resolved.is_file():
                continue
            try:
                if resolved.stat().st_size > _MAX_FILE_BYTES:
                    continue
                content = resolved.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if _is_relevant_source(resolved.suffix.lower(), content):
                checked_targets.append((resolved, content))

        if not checked_targets:
            return 0

        sections: list[str] = []
        internal_diags: list[str] = []
        for target_path, content in checked_targets:
            errs, internal_err = _run_static_check(plugin_root, target_path, content)
            try:
                display_path = str(target_path.relative_to(event_cwd))
            except ValueError:
                display_path = str(target_path)

            if internal_err:
                short_err = internal_err[:240]
                internal_diags.append(
                    f"[lqcd-master post-edit check] Internal verifier error for {display_path}: {short_err}"
                )
                continue

            if not errs:
                continue
            shown = errs[:_MAX_ERRORS]
            lines = [f"[lqcd-master post-edit check] {len(errs)} static error(s) in {display_path}:"]
            lines.extend(f"- {err}" for err in shown)
            if len(errs) > _MAX_ERRORS:
                lines.append(f"- ... ({len(errs) - _MAX_ERRORS} additional error(s) omitted)")
            sections.append("\n".join(lines))

        if not sections and not internal_diags:
            return 0

        parts: list[str] = []
        if sections:
            parts.append("\n\n".join(sections))
        if internal_diags:
            # Emit at most one bounded internal diagnostic block so output stays concise.
            parts.append(internal_diags[0])

        footer = (
            "Fix the reported error(s) and call `mcp__lqcd_tools__verify_lqcd_script` to confirm zero errors."
            if sections
            else "Automatic post-edit static verification could not complete; run `mcp__lqcd_tools__verify_lqcd_script` directly."
        )
        context = "\n\n".join(parts) + "\n\n" + footer
        if len(context) > _MAX_CONTEXT_CHARS:
            context = context[: _MAX_CONTEXT_CHARS - 3] + "..."

        output = {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": context,
            }
        }
        sys.stdout.write(json.dumps(output, ensure_ascii=False) + "\n")
        return 0
    except Exception:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
