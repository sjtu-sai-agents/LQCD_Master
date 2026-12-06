"""Analysis client settings and streaming behavior from the B version."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from openai import OpenAI
from utils.llm_client import LQCDLLMClient, _load_dotenv
from . import llm_call_log


class AnalysisLLMClient(LQCDLLMClient):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int | None = None,
        dotenv_path: str | Path = ".env",
        extra_body: dict[str, Any] | None = None,
    ):
        _load_dotenv(dotenv_path)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.gpugeek.com/v1")
        self.model = model or os.getenv("OPENAI_MODEL", "Vendor2/GPT-5.2")
        # The model name is sent exactly as configured. Thinking is a separate,
        # explicit setting (see _thinking_body); it used to be switched off by
        # silently renaming the model to `deepseek-chat` (commit 12b819c).
        self.reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT", "none").strip().lower()
        if self.reasoning_effort not in ("none", "low", "high", "max"):
            raise ValueError("OPENAI_REASONING_EFFORT must be none, low, high or max, "
                             f"got {self.reasoning_effort!r}")
        if max_retries is None:
            max_retries = int(os.getenv("OPENAI_MAX_RETRIES", "3"))
        timeout = float(os.getenv("OPENAI_TIMEOUT", "120.0"))
        self._client = (
            OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                max_retries=max_retries,
                timeout=timeout,
            )
            if self.api_key else None
        )
        # Record every call to files when LQCD_LLM_CALLS_DIR is set (utils/llm_call_log.py).
        # call_context (stage, skills) is filled in by SkillRunner; recorded_calls lists the files.
        self.call_context: dict[str, Any] = {}
        self.recorded_calls: list[Path] = []
        self._client = llm_call_log.wrap(self._client, self)
        # extra_body: provider-specific params. The thinking setting comes first;
        # OPENAI_EXTRA_BODY (or the argument) can add to or override it.
        self.extra_body = {**self._thinking_body(), **(extra_body or self._parse_extra_body())}

    def _thinking_body(self) -> dict[str, Any]:
        """DeepSeek thinking: reasoning_effort none = off, low/high/max = on.

        DeepSeek turns thinking ON when nothing is sent, so the value is always
        sent. Other providers get nothing (their allowed values differ).
        """
        if "deepseek.com" not in (self.base_url or ""):
            return {}
        return {"reasoning_effort": self.reasoning_effort}

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        if not self._client:
            return ""
        req: dict[str, Any] = {
            "model": model or self.model,
            "stream": stream,
            "messages": messages,
        }
        if temperature is not None:
            req["temperature"] = temperature
        if max_tokens is not None:
            req["max_tokens"] = max_tokens

        if self.extra_body:
            req["extra_body"] = self.extra_body

        if stream:
            try:
                stream_resp = self._client.chat.completions.create(**req)
            except Exception:
                return ""
            # With thinking on, DeepSeek streams reasoning_content first and the
            # answer (content) after it. Keep them apart: the answer is returned;
            # the reasoning only if no answer came at all (as _extract_content does).
            content_chunks: list[str] = []
            reasoning_chunks: list[str] = []
            for chunk in stream_resp:
                if not getattr(chunk, "choices", None):
                    continue
                delta = chunk.choices[0].delta
                if getattr(delta, "content", None):
                    content_chunks.append(delta.content)
                elif getattr(delta, "reasoning_content", None):
                    reasoning_chunks.append(delta.reasoning_content)
            return "".join(content_chunks) or "".join(reasoning_chunks)

        try:
            resp = self._client.chat.completions.create(**req)
        except Exception:
            return ""

        if not isinstance(resp, str) and not getattr(resp, "choices", None):
            return ""
        # Defend against custom API endpoints that return a raw string
        # instead of a parsed ChatCompletion object.
        if isinstance(resp, str):
            return resp
        return self._extract_content(resp.choices[0].message)
