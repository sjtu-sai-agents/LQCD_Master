"""Record every LLM call to files, when the environment variable LQCD_LLM_CALLS_DIR is set.

Every LLM call in this repository (brain, LQCDMaster planner / executor / skill
selection, analysis) goes through LQCDLLMClient._client.chat.completions.create.
wrap() puts a thin recorder around that one method. Per call it writes

    <dir>/<time>_<pid>_<n>_<stage>.md   request, all messages, thinking, reply
    <dir>/index.jsonl                    one line per call (time, stage, tokens, ...)

The caller gets exactly the object the API returned (a stream is passed through
chunk by chunk), so recording never changes what the code sees. If writing a
record fails, the reason goes to <dir>/errors.log and the call goes on.
Without LQCD_LLM_CALLS_DIR nothing is wrapped at all.
"""
import itertools
import json
import os
import re
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ENV = "LQCD_LLM_CALLS_DIR"
REPO = Path(__file__).resolve().parents[2]
_counter = itertools.count(1)          # numbers the calls of this process
_lock = threading.Lock()


def wrap(client, owner):
    """The OpenAI client, wrapped if LQCD_LLM_CALLS_DIR is set (else unchanged)."""
    folder = os.getenv(ENV, "").strip()
    if client is None or not folder:
        return client
    return RecordingClient(client, Path(folder), owner)


class RecordingClient:
    """Looks like the OpenAI client for .chat.completions.create; records each call."""

    def __init__(self, client, folder, owner):
        self._client = client
        self.folder = folder
        self.owner = owner                 # the LQCDLLMClient: call_context in, recorded_calls out
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def __getattr__(self, name):           # anything else: the real client
        return getattr(self._client, name)

    def _create(self, **request):
        call = {"started": datetime.now(), "t0": time.monotonic(), "request": request,
                "context": dict(getattr(self.owner, "call_context", None) or {}),
                "caller": _caller()}
        try:
            response = self._client.chat.completions.create(**request)
        except Exception as exc:
            self._write(call, {"status": f"error: {type(exc).__name__}: {exc}"})
            raise
        if request.get("stream"):
            return RecordingStream(response, lambda reply: self._write(call, reply))
        self._write(call, _reply_of(response))
        return response

    def _write(self, call, reply):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with _lock:
                number = next(_counter)
            label = re.sub(r"[^A-Za-z0-9_.-]+", "_", call["context"].get("stage") or call["caller"][0][2])
            path = self.folder / f"{call['started']:%Y%m%d-%H%M%S}_{os.getpid()}_{number:03d}_{label}.md"
            seconds = round(time.monotonic() - call["t0"], 1)
            path.write_text(_markdown(call, reply, seconds), encoding="utf-8")
            line = {"file": path.name, "started": call["started"].isoformat(timespec="seconds"),
                    "seconds": seconds, "pid": os.getpid(), "stage": call["context"].get("stage"),
                    "caller": _frame_text(call["caller"][0]), "model": call["request"].get("model"),
                    "status": reply.get("status", "ok"), "finish_reason": reply.get("finish_reason"),
                    "usage": reply.get("usage")}
            with open(self.folder / "index.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
            recorded = getattr(self.owner, "recorded_calls", None)
            if isinstance(recorded, list):
                recorded.append(path)
        except Exception as exc:                                   # never break the experiment
            _log_error(self.folder, call, exc)


class RecordingStream:
    """Passes the API stream through unchanged and collects it; records once at the end."""

    def __init__(self, stream, on_done):
        self._stream = stream
        self._on_done = on_done
        self._reply = {"content": [], "reasoning": [], "tool_calls": {}, "finish_reason": None,
                       "usage": None, "model": None, "id": None}
        self._status = "stream closed before its end"
        self._recorded = False

    def __iter__(self):
        try:
            for chunk in self._stream:
                self._add(chunk)
                yield chunk
            self._status = "ok"
        except Exception as exc:
            self._status = f"error while streaming: {type(exc).__name__}: {exc}"
            raise
        finally:
            self._finish()

    def close(self):
        try:
            if callable(getattr(self._stream, "close", None)):
                self._stream.close()
        finally:
            self._finish()

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def _add(self, chunk):
        reply = self._reply
        reply["id"] = getattr(chunk, "id", None) or reply["id"]
        reply["model"] = getattr(chunk, "model", None) or reply["model"]
        if getattr(chunk, "usage", None) is not None:
            reply["usage"] = _plain(chunk.usage)
        choices = getattr(chunk, "choices", None)
        if not choices:
            return
        reply["finish_reason"] = getattr(choices[0], "finish_reason", None) or reply["finish_reason"]
        delta = getattr(choices[0], "delta", None)
        if delta is None:
            return
        if getattr(delta, "content", None):
            reply["content"].append(delta.content)
        if getattr(delta, "reasoning_content", None):
            reply["reasoning"].append(delta.reasoning_content)
        for tc in getattr(delta, "tool_calls", None) or []:
            entry = reply["tool_calls"].setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            entry["id"] = tc.id or entry["id"]
            if tc.function:
                entry["name"] = tc.function.name or entry["name"]
                entry["arguments"] += tc.function.arguments or ""

    def _finish(self):
        if self._recorded:
            return
        self._recorded = True
        reply = self._reply
        self._on_done({"status": self._status, "content": "".join(reply["content"]),
                       "reasoning": "".join(reply["reasoning"]),
                       "tool_calls": [reply["tool_calls"][i] for i in sorted(reply["tool_calls"])],
                       "finish_reason": reply["finish_reason"], "usage": reply["usage"],
                       "model": reply["model"], "id": reply["id"]})


# ------------------------------------------------------------- helpers ------
def _reply_of(response):
    """What a non-streamed response said."""
    if isinstance(response, str):
        return {"status": "ok", "content": response}
    choices = getattr(response, "choices", None) or []
    if not choices:
        return {"status": "no choices in the response", "usage": _plain(getattr(response, "usage", None))}
    message = choices[0].message
    tool_calls = [{"id": tc.id, "name": tc.function.name if tc.function else "",
                   "arguments": tc.function.arguments if tc.function else ""}
                  for tc in getattr(message, "tool_calls", None) or []]
    return {"status": "ok", "content": getattr(message, "content", None) or "",
            "reasoning": getattr(message, "reasoning_content", None) or "",
            "tool_calls": tool_calls, "finish_reason": getattr(choices[0], "finish_reason", None),
            "usage": _plain(getattr(response, "usage", None)),
            "model": getattr(response, "model", None), "id": getattr(response, "id", None)}


def _plain(value):
    """API objects (usage, ...) as plain dicts for JSON."""
    if value is None or isinstance(value, (dict, str, int, float)):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return str(value)


def _caller():
    """The repository functions that made the call, innermost first (at most 4)."""
    skip = ("llm_call_log.py", "llm_client.py")
    frames = []
    for frame in reversed(traceback.extract_stack()[:-1]):
        path = Path(frame.filename).resolve()
        if REPO in path.parents and path.name not in skip and "site-packages" not in path.parts:
            frames.append((str(path.relative_to(REPO)), frame.lineno, frame.name))
    return frames[:4] or [("?", 0, "unknown")]


def _frame_text(frame):
    return f"{frame[0]}:{frame[1]} {frame[2]}"


def _fence(text, kind="text"):
    """A fenced block that cannot be broken by backticks inside the text."""
    text = text if isinstance(text, str) else json.dumps(text, indent=1, ensure_ascii=False, default=str)
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{kind}\n{text}\n{fence}\n"


def _tokens(usage):
    if not isinstance(usage, dict):
        return "-"
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    text = f"prompt {usage.get('prompt_tokens')}, completion {usage.get('completion_tokens')}"
    return text + (f" (reasoning {reasoning})" if reasoning else "")


def _markdown(call, reply, seconds):
    """One call as a readable markdown file."""
    request = call["request"]
    context = call["context"]
    rows = [("started", f"{call['started']:%Y-%m-%d %H:%M:%S}"), ("seconds", seconds),
            ("process", f"pid {os.getpid()}"),
            ("called from", " ← ".join(_frame_text(f) for f in call["caller"])),
            ("stage", context.get("stage", "-")),
            ("skills", ", ".join(context.get("skills", [])) or "-"),
            ("model", request.get("model")), ("status", reply.get("status", "ok")),
            ("finish_reason", reply.get("finish_reason", "-")), ("tokens", _tokens(reply.get("usage")))]
    out = [f"# LLM call: {context.get('stage') or call['caller'][0][2]}\n",
           "| | |\n|---|---|"] + [f"| {key} | {str(value).replace('|', '/')} |" for key, value in rows]
    settings = {k: v for k, v in request.items() if k not in ("messages", "tools")}
    out += ["\n## Request settings\n", _fence(settings, "json")]
    if request.get("tools"):
        out += [f"## Tools offered ({len(request['tools'])})\n", _fence(request["tools"], "json")]
    messages = request.get("messages") or []
    out.append(f"## Messages sent ({len(messages)})\n")
    for i, message in enumerate(messages, 1):
        message = message if isinstance(message, dict) else {"role": "?", "content": str(message)}
        title = message.get("role", "?") + (f" (tool call {message['tool_call_id']})"
                                            if message.get("tool_call_id") else "")
        out.append(f"### {i}. {title}\n")
        if message.get("reasoning_content"):
            out += ["Thinking:\n", _fence(message["reasoning_content"])]
        if message.get("content"):
            out.append(_fence(message["content"]))
        if message.get("tool_calls"):
            out += ["Tool calls:\n", _fence(message["tool_calls"], "json")]
    out += ["## Thinking\n", _fence(reply.get("reasoning") or "(none)"),
            "## Reply\n", _fence(reply.get("content") or "(empty)")]
    if reply.get("tool_calls"):
        out += ["## Tool calls requested\n", _fence(reply["tool_calls"], "json")]
    return "\n".join(out)


def _log_error(folder, call, exc):
    """Recording failed: one line in errors.log; if even that fails, stderr."""
    line = (f"{datetime.now():%Y-%m-%d %H:%M:%S} pid {os.getpid()} "
            f"stage={call['context'].get('stage')} caller={_frame_text(call['caller'][0])} "
            f"model={call['request'].get('model')}: {type(exc).__name__}: {exc}\n")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "errors.log", "a", encoding="utf-8") as handle:
            handle.write(line)
    except Exception:
        print(f"[llm_call_log] could not record an LLM call: {line}", file=sys.stderr)
