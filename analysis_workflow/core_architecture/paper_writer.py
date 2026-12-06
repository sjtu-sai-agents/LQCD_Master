from __future__ import annotations

"""Paper Writer: generate manuscript.md from confirmed results, then critique
and rewrite. Subject to confirmation #4.
"""

from datetime import datetime
import re
from pathlib import Path
from typing import Any

from utils.io_utils import write_json, write_text

from .base import AnalysisAgentBase


class PaperWriterAgent(AnalysisAgentBase):
    OWNER = "PaperWriter"

    def __init__(self, llm_client: Any, tool_client: Any, run_dir: Path):
        super().__init__(llm_client, tool_client, run_dir)
        self.output_dir = run_dir / "analysis" / "output"
        self.paper_dir = self.output_dir / "paper_writer"
        self.paper_dir.mkdir(parents=True, exist_ok=True)

        self.write_payload: dict[str, Any] = {}
        self.critique_payload: dict[str, Any] = {}
        self.rewrite_payload: dict[str, Any] = {}
        self.stage_traces: dict[str, list[dict[str, Any]]] = {}

    def write(
        self, task: str, result_index: dict[str, Any]
    ) -> dict[str, Any]:
        payload, trace = self._run_stage(
            stage="write",
            build_messages=lambda: self._build_user_message(
                "write", task=task, result_index=result_index
            ),
            task=task,
        )
        self.write_payload = payload
        self.stage_traces["write"] = trace
        return {
            "manuscript_md": str(payload.get("manuscript_md") or payload.get("manuscript") or ""),
            "manuscript_tex": str(payload.get("manuscript_tex") or payload.get("latex") or ""),
        }

    def critique(
        self, task: str, result_index: dict[str, Any], manuscript: dict[str, Any]
    ) -> dict[str, Any]:
        payload, trace = self._run_stage(
            stage="critique",
            build_messages=lambda: self._build_user_message(
                "critique", task=task, result_index=result_index, manuscript=manuscript
            ),
            task=task,
        )
        self.critique_payload = self._normalize_critique(payload)
        self.stage_traces["critique"] = trace
        return self.critique_payload

    def rewrite(
        self,
        task: str,
        result_index: dict[str, Any],
        manuscript: dict[str, Any],
        critique: dict[str, Any],
        feedback: str = "",
    ) -> dict[str, Any]:
        payload, trace = self._run_stage(
            stage="rewrite",
            build_messages=lambda: self._build_user_message(
                "rewrite",
                task=task,
                result_index=result_index,
                manuscript=manuscript,
                critique=critique,
                feedback=feedback,
            ),
            task=task,
        )
        self.rewrite_payload = payload
        self.stage_traces["rewrite"] = trace
        return {
            "manuscript_md": str(
                payload.get("manuscript_md") or payload.get("manuscript") or manuscript.get("manuscript_md", "")
            ),
            "manuscript_tex": str(
                payload.get("manuscript_tex") or payload.get("latex") or manuscript.get("manuscript_tex", "")
            ),
        }

    def persist(self, manuscript_md: str, manuscript_tex: str, critique: dict[str, Any]) -> None:
        write_text(self.paper_dir / "manuscript.md", manuscript_md)
        if manuscript_tex:
            manuscript_tex = self._ensure_figure_search_path(manuscript_tex)
            write_text(self.paper_dir / "manuscript.tex", manuscript_tex)
        write_json(self.paper_dir / "critique.json", critique)
        write_json(
            self.paper_dir / "paper_generation.json",
            {
                "write_payload": self.write_payload,
                "critique_payload": self.critique_payload,
                "rewrite_payload": self.rewrite_payload,
                "stage_traces": self.stage_traces,
                "final_manuscript": manuscript_md,
                "updated_at": datetime.now().isoformat(),
            },
        )
        # The manuscript references figures with `figures/<name>` relative paths
        # (md `figures/...` and tex `\graphicspath{{figures/}}`), but figures are
        # produced in the analysis output figures directory, not under
        # paper_writer/. Copy the figures directory into paper_writer/ so the
        # relative references resolve.
        self._copy_figures_into_paper_dir()

    @staticmethod
    def _ensure_figure_search_path(source: str) -> str:
        """Resolve bare image names against the copied figures directory.

        Keep existing literal graphicspath entries and make repeated saves
        idempotent. Insert after package loading when no declaration exists.
        """
        pattern = r"(?m)^(\s*)\\graphicspath\s*\{((?:\s*\{[^{}]*\})*\s*)\}"
        match = re.search(pattern, source)
        if match:
            paths = match.group(2)
            if re.search(r"\{\s*(?:\./)?figures/\s*\}", paths):
                return source
            replacement = match.group(1) + r"\graphicspath{" + paths + "{figures/}}"
            return source[:match.start()] + replacement + source[match.end():]
        marker = r"\begin{document}"
        if marker in source:
            return source.replace(marker, "\\graphicspath{{figures/}}\n\n" + marker, 1)
        return source

    def _find_figures_dir(self) -> Path | None:
        """Locate the canonical figure directory used by build_output_index."""
        candidate = self.output_dir / "figures"
        return candidate if candidate.is_dir() else None

    def _copy_figures_into_paper_dir(self) -> None:
        r"""Copy the produced figures directory into paper_dir/figures/.

        This makes the manuscript's `figures/<name>` relative references
        (and `\graphicspath{{figures/}}`) resolve when the paper is rendered
        from paper_writer/. Image files are copied; a stale copy is cleared
        first so removed figures do not linger.
        """
        import shutil

        src = self._find_figures_dir()
        dst = self.paper_dir / "figures"

        if src is None:
            return
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    @staticmethod
    def has_blocking_critique(critique: dict[str, Any]) -> bool:
        return bool(critique.get("errors", []))

    # -- prompt routing -----------------------------------------------------
    def _load_system_prompt(self, stage: str) -> str:
        mapping = {
            "write": "paper_writer/write_system.md",
            "critique": "paper_writer/critique_system.md",
            "rewrite": "paper_writer/rewrite_system.md",
        }
        return (
            self.prompt_loader.load(mapping[stage])
            + "\n\nResults template (runtime results.json):\n"
            + self.prompt_loader.load("results_template.json")
        )

    def _fallback_tools(self, stage: str) -> list[str]:
        # Paper writing is grounded solely in confirmed results; no external tools.
        return []

    def _build_user_message(
        self,
        stage: str,
        *,
        task: str,
        result_index: dict[str, Any],
        manuscript: dict[str, Any] | None = None,
        critique: dict[str, Any] | None = None,
        feedback: str = "",
    ) -> str:
        if stage == "write":
            return (
                f"{self.prompt_loader.load('paper_writer/write_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Confirmed analysis results index:\n"
                f"{self._json_dump(result_index)}\n\n"
                f"{self._data_hint(result_index)}\n\n"
                f"{self._figures_hint(result_index)}"
            )
        if stage == "critique":
            return (
                f"{self.prompt_loader.load('paper_writer/critique_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Confirmed analysis results index:\n"
                f"{self._json_dump(result_index)}\n\n"
                f"{self._data_hint(result_index)}\n\n"
                f"{self._figures_hint(result_index)}"
                "Current manuscript:\n"
                f"{manuscript.get('manuscript_md', '') if manuscript else ''}\n\n"
                "Current LaTeX manuscript:\n"
                f"{manuscript.get('manuscript_tex', '') if manuscript else ''}\n"
            )
        if stage == "rewrite":
            feedback_block = f"\nUser feedback:\n{feedback}\n" if feedback else ""
            current_tex = manuscript.get('manuscript_tex', '') if manuscript else ''
            tex_block = f"\nCurrent LaTeX manuscript:\n{current_tex}\n" if current_tex else ""
            return (
                f"{self.prompt_loader.load('paper_writer/rewrite_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Confirmed analysis results index:\n"
                f"{self._json_dump(result_index)}\n\n"
                "Current manuscript:\n"
                f"{manuscript.get('manuscript_md', '') if manuscript else ''}\n\n"
                f"{tex_block}"
                "Critique:\n"
                f"{self._json_dump(critique or {})}\n"
                f"{feedback_block}"
            )
        raise ValueError(f"unknown paper_writer stage: {stage}")

    @staticmethod
    def _figures_hint(result_index: dict[str, Any]) -> str:
        figures = result_index.get("figures", []) if isinstance(result_index, dict) else []
        if not figures:
            return ""
        lines = [
            "Produced figure files:",
        ]
        for f in figures:
            if isinstance(f, dict):
                lines.append(f"  - {f.get('rel') or f.get('name') or f.get('path')}")
            else:
                lines.append(f"  - {f}")
        return "\n".join(lines)

    @staticmethod
    def _data_hint(result_index: dict[str, Any]) -> str:
        if not isinstance(result_index, dict):
            return ""
        lines = ["Optional input provenance (paths and mappings need not appear in the manuscript):"]
        loc = result_index.get("data_location")
        if loc:
            lines.append(f"  - data_location: {loc}")
        sources = result_index.get("data_sources", [])
        if sources:
            # Summarize rather than dumping every file path.
            names = {s.get("name", "") for s in sources if isinstance(s, dict) and s.get("name")}
            formats = {s.get("format", "") for s in sources if isinstance(s, dict) and s.get("format")}
            shapes = {str(s.get("shape", "")) for s in sources if isinstance(s, dict) and s.get("shape")}
            lines.append(f"  - n_sources: {len(sources)}")
            if names:
                sample_names = sorted(names)[:3]
                lines.append(f"  - file naming (sample): {', '.join(sample_names)}")
            if formats:
                lines.append(f"  - format: {', '.join(sorted(formats))}")
            if shapes:
                lines.append(f"  - shape: {', '.join(sorted(shapes))}")
        return "\n".join(lines)

    def _normalize_critique(self, payload: dict[str, Any]) -> dict[str, Any]:
        errors = payload.get("errors", [])
        if "errors" not in payload or not isinstance(errors, list):
            errors = ["Critique response must contain an errors array"]
        warnings = payload.get("warnings", [])
        if not isinstance(errors, list):
            errors = [errors] if errors else []
        if not isinstance(warnings, list):
            warnings = [warnings] if warnings else []
        return {
            "summary": str(payload.get("summary", "")).strip(),
            "errors": [str(e) for e in errors if e],
            "warnings": [str(w) for w in warnings if w],
        }
