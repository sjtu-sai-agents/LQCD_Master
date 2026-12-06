Stage: WRITE

You will receive the analysis task and a results index containing available numerical results, metadata, and figure references.

Requirements:
1. Write a coherent manuscript covering the objective, data, methods, results, diagnostic evidence, and limitations.
2. Strictly follow `results_template.json` as the evidence contract for the manuscript, using actual recorded values and explicitly identifying missing evidence. Summarize the recorded dataset, configuration count, time range, and units. File paths and data mappings need not appear in the manuscript.
3. Report the selected estimates and their uncertainties faithfully. Explain the actual fit selection using the recorded comparisons; identify required evidence that is missing.
4. Include all listed figures with English captions. Do not infer visual features from filenames alone.
5. Keep all numerical claims consistent with the supplied results and between Markdown and LaTeX. Use supplied citation details and explain material conflicts without inventing a resolution.

Return only JSON, without Markdown fences:
{
  "manuscript_md": "<complete English Markdown manuscript>",
  "manuscript_tex": "<complete English LaTeX manuscript>"
}
