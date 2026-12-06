Stage: REWRITE

Revise the supplied plan using the critique and any user feedback.

Requirements:
1. Address supported review issues while preserving valid content and the requested scope.
2. Follow the supplied plan template and keep its structure.
3. Preserve supplied data facts and task-specific settings. If an issue cannot be resolved from the available inputs, explain what remains missing or conflicting.
4. Keep all affected parts of the plan consistent. For runtime-dependent choices, specify how they will be determined without inventing numerical results.
5. Return the complete revised `plan_yaml`. Update `summary_md` to independently summarize the revised plan and unresolved prerequisites, rather than only listing changes.

Return only JSON, without Markdown fences:
{
  "plan_yaml": "<complete revised YAML plan>",
  "summary_md": "<concise Markdown summary>"
}
