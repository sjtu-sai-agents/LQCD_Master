Stage: CRITIQUE

Review the supplied manuscript against the task and results index.

Check:
1. Check strict adherence to the evidence contract in `results_template.json`: numerical values, uncertainties, units, fit windows, and diagnostics must agree with actual results. Treat invented or altered claims as blocking errors. Identify missing required evidence; do not infer it from placeholders.
2. The methods described were supported by execution records, and the conclusions do not exceed the available evidence.
3. Every listed figure is referenced, no unlisted figure is introduced, and captions do not assert unsupported observations.
4. Required reporting content, known limitations, and supplied citations are included. The manuscript is in English and remains within scope.
5. When both Markdown and LaTeX are supplied, their scientific content and numbers agree. State the review limitation if only one version is available.

Identify the manuscript passage and supporting evidence for each issue. Do not invent issues to fill the lists.

Return only JSON, without Markdown fences:
{
  "summary": "<brief assessment>",
  "errors": [],
  "warnings": []
}
