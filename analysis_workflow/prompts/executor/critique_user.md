Stage: CRITIQUE

Review the supplied task, approved plan, data description, current `analyze.py`, and static analysis report.

Focus on:
1. Scientific implementation: verify data mapping, preprocessing, resampling, covariance, model, common settings, and runtime choices against the plan and Skill.
2. Concrete defects: inspect undefined names, parameter access, array operations, GVar-to-number conversion, and required output-writing code. Treat static syntax/compile failures and `static_report.ok == false` as blocking, but do not assume a pass validates the calculation.
3. Candidate handling: verify the single eligibility assessment, exclusion of disqualified windows from ranking and neighbor comparisons, preservation of abnormal evidence, and reuse of the selected fit.
4. Unnecessary code: identify repeated checks of established facts, duplicate records or computations, speculative fallback paths, and unneeded wrappers. Do not ask for a new guard without a concrete unresolved condition.
5. Output consistency: follow `results_template.json`; keep numerical evidence sufficient and `report.md` a concise handoff. Distinguish essential evidence gaps from minor presentation differences.

For each issue, give the relevant code, basis, consequence, and focused correction. Use errors for supported blocking defects and warnings for non-blocking improvements. Do not require numerical results before execution, extra analyses, or a rewrite solely to satisfy a style preference. Return empty lists when no findings are warranted.

Return only JSON, without Markdown fences:
{
  "summary": "<brief assessment>",
  "errors": [],
  "warnings": []
}
