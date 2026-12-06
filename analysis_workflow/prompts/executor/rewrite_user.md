Stage: REWRITE

Revise the supplied `analyze.py` using the critique, static analysis report, and any user or execution feedback.

Requirements:
1. Fix supported blocking defects first. Preserve correct calculations and reasonable function structure; do not use optional warnings to expand the task or perform an unrelated rewrite.
2. Locate faults using the supplied code and any tracebacks. Distinguish implementation failure from an honest no-result outcome; do not change the analysis to manufacture success.
3. Preserve the Skill's candidate policy and required evidence. Keep eligibility assessment in one place, reuse result records, and do not reintroduce duplicate guards or speculative fallback paths.
4. Follow `results_template.json` and the existing runtime interface. Preserve failed-window evidence and a concise `report.md` handoff. A minor formatting issue is not grounds to redesign output handling.
5. Return the complete corrected script. Update `analysis_settings` only as needed to reflect supplied inputs and agreed policy settings; computed selections and fitted values belong in runtime outputs.
6. If essential information remains missing or requirements conflict, preserve a clear failure with its actual reason rather than guessing. Unsupported review requests should not displace correct behavior.

Return only JSON, without Markdown fences:
{
  "analyze_py": "<complete corrected Python source>",
  "analysis_settings": {}
}
