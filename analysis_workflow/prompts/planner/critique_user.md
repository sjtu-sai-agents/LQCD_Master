Stage: CRITIQUE

Review the supplied task, data description, and current plan. Focus on:
1. Task matching: verify that the objective, target observable, and methods follow the task and applicable Skill.
2. Analysis consistency: check data interpretation, preprocessing, resampling, covariance, fitting, and outputs against supplied facts and instructions. For runtime-dependent choices, assess the determination procedure, not numerical outcomes that are not yet available.
3. Implementation clarity: check whether the plan gives the Executor enough information to write correct code, including how to resolve essential unknowns and handle failed fits. Check that `plan_yaml` is valid YAML, follows any supplied template, and agrees with `summary_md`.

Report problems, risks, and revision directions. Identify the relevant plan field and basis for each issue. Do not rewrite the plan or return a new `plan_yaml`.

Use `errors` only for blocking issues that could cause execution failure or incorrect scientific results, including unresolved essential implementation decisions. Put non-critical risks and optional improvements in `warnings`. If there are no blocking issues, return an empty `errors` list; do not invent issues to fill any list.

Return only JSON, without Markdown fences:
{
  "summary": "<brief assessment>",
  "errors": [],
  "warnings": [],
  "revision_instructions": []
}
