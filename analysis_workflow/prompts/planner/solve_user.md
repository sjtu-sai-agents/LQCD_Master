Stage: SOLVE

You will receive:
- the user's analysis task
- the supplied data description, including any task-specific settings
- the plan template

Requirements:
1. Identify the physical objective, target observable, and relevant data.
2. Fill the plan template using the supplied facts and analysis instructions. Make the plan clear enough to guide the Executor in writing code.
3. Preserve supplied data facts. Identify missing information and how it should be resolved; do not replace unknown facts with guessed defaults.
4. For choices requiring computation, describe the determination procedure rather than inventing final values.
5. `summary_md` must briefly explain the analysis objective, main choices, and unresolved prerequisites.

Return only JSON, without Markdown fences:
{
  "plan_yaml": "<complete YAML plan>",
  "summary_md": "<concise Markdown summary>"
}
