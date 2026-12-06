"""B-version response handling for the analysis stages."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from utils.io_utils import extract_json_from_text
from utils.skill_utils import LLMAPIError, SkillContext, SkillRunner, SkillSelection

_REPO = Path(__file__).resolve().parents[2]


def _repo_path(path: Path) -> str:
    """A skill file as a path relative to the repository (for the LLM call records)."""
    try:
        return str(Path(path).resolve().relative_to(_REPO))
    except ValueError:
        return str(path)


class GenerationResponseError(ValueError):
    """The code-generation response is unusable, before any code review."""

    def __init__(self, kind: str, message: str):
        self.kind = kind
        self.stage = ""
        super().__init__(message)


class AnalysisSkillRunner(SkillRunner):
    DEFAULT_TOOL_BUDGET: dict[str, int] = {
        "execute": 3,
        "web_search": 2,
        "web_parse": 2,
    }

    def run(self, context: SkillContext, *args: Any, **kwargs: Any
            ) -> tuple[dict[str, Any], list[dict[str, Any]], SkillSelection]:
        """_run, with the stage named in the LLM call records (llm_call_log.py)."""
        self.llm.call_context = {"stage": context.stage}
        try:
            return self._run(context, *args, **kwargs)
        finally:
            self.llm.call_context = {}

    def _run(
        self,
        context: SkillContext,
        base_system_prompt: str,
        user_message: str,
        fallback_tools: list[str] | None = None,
        tool_budget: dict[str, int] | None = None,
        max_tokens: int | None = None,
        require_code: bool = False,
        response_observer: Any = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], SkillSelection]:
        if not getattr(self.llm, "enabled", False) or not getattr(self.llm, "_client", None):
            if require_code:
                raise GenerationResponseError("client_unavailable", "LLM client is unavailable")
            return {}, [], SkillSelection(route_mode="semantic_llm_unavailable", raw_response={"knowledge_skills": []})

        selection = self._select_skills(context)
        knowledge_skills = [self.registry.get(name) for name in selection.knowledge_skills if self.registry.has(name)]
        self.llm.call_context = {"stage": context.stage,
                                 "skills": [_repo_path(skill.skill_file) for skill in knowledge_skills]}
        tool_names = self.router.tools_for_skills([skill.name for skill in knowledge_skills], fallback_tools=fallback_tools)
        self._print_skill_run(context, knowledge_skills, tool_names)

        # Per-tool call cap. Tools that hit their budget are dropped from
        # subsequent rounds, forcing the LLM to produce the final JSON instead
        # of re-invoking a tool (e.g. `execute`) indefinitely.
        budget = dict(tool_budget) if tool_budget is not None else dict(self.DEFAULT_TOOL_BUDGET)
        tool_call_counts: dict[str, int] = {}

        system_message = self.assembler.build_system_message(base_system_prompt, knowledge_skills)
        conversation: list[dict[str, Any]] = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message.strip()},
        ]
        tool_trace: list[dict[str, Any]] = []

        for _ in range(8):
            available_tool_names = [
                name for name in tool_names
                if name not in budget or tool_call_counts.get(name, 0) < budget[name]
            ]
            tools = self.tool_registry.build_openai_tools(available_tool_names)
            msg = self._create_completion_message(
                conversation, tools, max_tokens=max_tokens, response_observer=response_observer,
            )
            if msg is None:
                if require_code:
                    raise GenerationResponseError("empty_response", "No code response message was returned")
                return {}, tool_trace, selection

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
            }
            if hasattr(msg, "reasoning_content") and msg.reasoning_content:
                assistant_msg["reasoning_content"] = msg.reasoning_content
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                assistant_msg["tool_calls"] = []
                for tc in tool_calls:
                    fn_name = tc.function.name if tc.function else ""
                    fn_args_str = tc.function.arguments if tc.function else "{}"
                    assistant_msg["tool_calls"].append(
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "arguments": fn_args_str,
                            },
                        }
                    )
            conversation.append(assistant_msg)

            if not tool_calls:
                payload = self._parse_payload_from_text(
                    msg.content or "", require_code=require_code,
                    finish_reason=getattr(msg, "finish_reason", None),
                )
                return payload, tool_trace, selection

            for tc in tool_calls:
                fn_name = tc.function.name if tc.function else ""
                fn_args_str = tc.function.arguments if tc.function else "{}"
                try:
                    fn_args = json.loads(fn_args_str) if fn_args_str else {}
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                except json.JSONDecodeError:
                    fn_args = {}

                # Call-level budget check: skip a tool call that has already
                # reached its cap within this run (covers parallel calls that
                # arrive in a single assistant message, which a round-level
                # check alone cannot cap).
                if fn_name in budget and tool_call_counts.get(fn_name, 0) >= budget[fn_name]:
                    result = {
                        "error": "tool_budget_exceeded",
                        "tool": fn_name,
                        "hint": "Consolidate into a single call and return your JSON now.",
                    }
                else:
                    self._print_tool_call(context, fn_name)
                    try:
                        result = self.tool_registry.handle(fn_name, fn_args)
                    except Exception as e:
                        result = {"error": str(e), "tool": fn_name}

                tool_call_counts[fn_name] = tool_call_counts.get(fn_name, 0) + 1
                tool_trace.append(
                    {
                        "tool_name": fn_name,
                        "tool_args": fn_args,
                        "tool_result": result,
                    }
                )
                def _json_fallback(o):
                    if isinstance(o, bytes):
                        return o.decode('utf-8', errors='replace')
                    return repr(o)
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False, default=_json_fallback),
                    }
                )

        if require_code:
            raise GenerationResponseError("tool_turn_limit", "No code response before the tool-turn limit")
        return {"error": "max_turns_exceeded", "raw_text": ""}, tool_trace, selection

    def _select_skills(self, context: SkillContext) -> SkillSelection:
        candidates = self.router.candidate_skills(context)
        forced_names = self._filter_existing_skill_names(self.router.forced_skills_for_stage(context.stage))
        if not candidates:
            return SkillSelection(
                knowledge_skills=forced_names,
                route_mode="semantic_llm",
                raw_response={"knowledge_skills": []},
            )
        if not getattr(self.llm, "enabled", False):
            return SkillSelection(
                knowledge_skills=forced_names,
                route_mode="semantic_llm_unavailable",
                raw_response={"knowledge_skills": []},
            )

        # Fast path: when every candidate skill is already force-enabled for
        # this stage, there is no real choice left for the semantic router to
        # make, so skip the extra LLM routing round-trip entirely. In the
        # current Analysis setup there is exactly one skill
        # (lqcd-2pt-analysis) and stage_forced_skills pins it to every stage,
        # so this removes one redundant ~4s LLM call per stage (7+ stages).
        candidate_names = {skill.name for skill in candidates}
        if candidate_names <= set(forced_names):
            return SkillSelection(
                knowledge_skills=forced_names,
                route_mode="forced_only",
                raw_response={"knowledge_skills": list(forced_names)},
            )

        raw_response = self.llm.chat_json(
            self._build_selector_messages(context, candidates),
            stream=False,
            temperature=0,
            max_tokens=4000,
            model=self.llm.model,
        )
        selected_names, route_mode = self._normalize_selected_names(raw_response, candidates)
        for name in forced_names:
            if name not in selected_names:
                selected_names.append(name)
        return SkillSelection(
            knowledge_skills=selected_names,
            route_mode=route_mode,
            raw_response=raw_response if isinstance(raw_response, dict) else {},
        )

    def _create_completion_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int | None = None,
        response_observer: Any = None,
    ) -> Any:
        """Collect one complete stream; retry interrupted requests from scratch.

        Persist response evidence before parsing. Do not combine reasoning with
        the final answer or combine partial content from different requests.
        """
        req: dict[str, Any] = {
            "model": self.llm.model, "messages": messages,
            "stream": True, "temperature": 0.3,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            req["max_tokens"] = max_tokens
        if tools:
            req.update(tools=tools, tool_choice="auto")
        if getattr(self.llm, "extra_body", None):
            req["extra_body"] = self.llm.extra_body

        for attempt in range(1, 4):
            started = time.monotonic()
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_call_deltas: dict[int, dict[str, Any]] = {}
            record: dict[str, Any] = {
                "attempt": attempt,
                "request": {"model": self.llm.model, "max_tokens": max_tokens,
                            "extra_body": getattr(self.llm, "extra_body", None) or {},
                            "temperature": 0.3, "stream": True,
                            "message_chars": sum(len(str(m.get("content", ""))) for m in messages)},
                "response_id": None, "response_model": None,
                "finish_reason": None, "usage": None, "error": None,
            }
            stream, failure = None, None
            try:
                stream = self.llm._client.chat.completions.create(**req)
                for chunk in stream:
                    record["response_id"] = getattr(chunk, "id", None) or record["response_id"]
                    record["response_model"] = getattr(chunk, "model", None) or record["response_model"]
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        record["usage"] = usage.model_dump(mode="json") if hasattr(usage, "model_dump") else usage
                    choices = getattr(chunk, "choices", None)
                    if not choices:
                        continue  # A final usage-only chunk may have no choices.
                    choice = choices[0]
                    if getattr(choice, "finish_reason", None):
                        record["finish_reason"] = choice.finish_reason
                    delta = getattr(choice, "delta", None)
                    if delta is None:
                        continue
                    if getattr(delta, "content", None):
                        content_parts.append(delta.content)
                    if getattr(delta, "reasoning_content", None):
                        reasoning_parts.append(delta.reasoning_content)
                    for tc_delta in getattr(delta, "tool_calls", None) or []:
                        d = tool_call_deltas.setdefault(tc_delta.index, {
                            "id": "", "function": {"name": "", "arguments": ""},
                        })
                        if tc_delta.id:
                            d["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                d["function"]["name"] = tc_delta.function.name
                            if tc_delta.function.arguments:
                                d["function"]["arguments"] += tc_delta.function.arguments
                if record["finish_reason"] is None:
                    raise LLMAPIError("Stream ended without a terminal finish_reason")
            except Exception as exc:
                failure = exc
                record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            finally:
                if stream is not None and callable(getattr(stream, "close", None)):
                    try:
                        stream.close()
                    except Exception as exc:
                        record["close_error"] = {"type": type(exc).__name__, "message": str(exc)}

            record.update(raw_content="".join(content_parts),
                          raw_reasoning_content="".join(reasoning_parts),
                          raw_tool_calls=[tool_call_deltas[i] for i in sorted(tool_call_deltas)],
                          duration_seconds=round(time.monotonic() - started, 3))
            if response_observer is not None:
                response_observer(record)
            if failure is not None:
                if attempt < 3:
                    print(f"[SkillRunner] Request/stream failed (attempt {attempt}/3): "
                          f"{type(failure).__name__}: {failure}; starting a new request")
                    time.sleep(2 ** (attempt - 1))
                    continue
                raise LLMAPIError(
                    f"LLM request/stream failed after 3 attempts: {failure}",
                    status_code=getattr(failure, "status_code", None),
                ) from failure

            tool_calls = [SimpleNamespace(id=d["id"], function=SimpleNamespace(**d["function"]))
                          for d in record["raw_tool_calls"]]
            return SimpleNamespace(content=record["raw_content"],
                                   reasoning_content=record["raw_reasoning_content"],
                                   tool_calls=tool_calls or None,
                                   finish_reason=record["finish_reason"], usage=record["usage"])

    def _parse_payload_from_text(
        self, text: str, *, require_code: bool = False, finish_reason: str | None = None,
    ) -> dict[str, Any]:
        text = (text or "").strip()
        if require_code:
            if finish_reason == "length":
                raise GenerationResponseError("truncated", "Code response was truncated (finish_reason=length)")
            if finish_reason not in (None, "stop"):
                raise GenerationResponseError("incomplete_response", f"Code response ended with finish_reason={finish_reason}")
            if not text:
                raise GenerationResponseError("empty_response", "Code response is empty")
            # Accept only an entire JSON object or one entire JSON fence.
            # Never search inside Python strings for incidental dictionaries.
            fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
            if fence:
                text = fence.group(1)
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise GenerationResponseError(
                    "invalid_json", f"Code response is not complete JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}",
                ) from exc
            if not isinstance(payload, dict):
                raise GenerationResponseError("invalid_envelope", "Code response must be a JSON object")
            if not isinstance(payload.get("analyze_py"), str) or not payload["analyze_py"].strip():
                raise GenerationResponseError("missing_code", "Code response has no nonempty analyze_py string")
            return payload

        if not text:
            return {}
        text = self.llm._strip_code_fence(text)
        try:
            payload = json.loads(text)
            return payload if isinstance(payload, dict) else {}
        except json.JSONDecodeError:
            extracted = self.llm._extract_json_obj(text)
            if extracted is not None:
                return extracted
            return extract_json_from_text(text)
