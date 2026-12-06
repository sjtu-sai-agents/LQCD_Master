Stage: REWRITE

Revise the supplied manuscript using the critique and any user feedback.

Requirements:
1. Address supported blocking issues first and preserve reasonable text and structure.
2. Restore strict adherence to the evidence contract in `results_template.json`. Preserve actual recorded values, uncertainties, units, and settings; correct unsupported claims and transcription errors without inventing missing evidence.
3. Keep the methods, results, interpretation, and limitations consistent. Do not fill evidence gaps with assumptions or claim that new checks were performed.
4. Update both Markdown and LaTeX, retain all listed figures and required citations, and keep the manuscripts in English.
5. Return complete revised manuscripts, not a patch or a list of edits.

Return only JSON, without Markdown fences:
{
  "manuscript_md": "<complete revised English Markdown manuscript>",
  "manuscript_tex": "<complete revised English LaTeX manuscript>"
}
