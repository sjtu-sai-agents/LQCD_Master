Stage: GENERATE

You will receive the analysis task, approved plan, and data description.

Requirements:
1. Implement the plan and applicable Skill in one complete `analyze.py`, with no omitted functions or placeholder calculations. Retain readable function blocks and `main()`.
2. Use the supplied mapping and confirmed facts directly. Determine data-dependent choices during execution; do not guess their final values or add validation for hypothetical configurations.
3. Reuse computed objects and candidate records for comparisons, figures, and output. Apply the prescribed candidate conditions once; retain abnormal evidence without admitting disqualified windows to selection or neighbor comparisons.
4. Follow `results_template.json`. Write the required numerical evidence and a concise `report.md` handoff; a report path is not a substitute for evidence.
5. In `analysis_settings`, record only supplied inputs and policy settings known before execution. Computed selections and fitted results belong in runtime outputs.

Return only JSON, without Markdown fences:
{
  "analyze_py": "<complete Python source>",
  "analysis_settings": {}
}
