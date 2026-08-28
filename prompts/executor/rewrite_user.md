Stage: EXECUTOR_REWRITER

Requirements:

- continue to maintain a single shared main script `main.py`;
- the single submission command should only pass the resource path and `{cfg}` configuration placeholder; other runtime details should be written back into `main.py`, not make the command line excessively long;
- preserve a configuration-number component in every generated data filename, so uncommenting the batch loop cannot overwrite prior configurations;
- do not output the complete Slurm script text, only output the submit spec;
- if there are only warnings and no errors, and the user has not requested a modification, do not perform a major rewrite just to fix warnings;
- if static analysis results are provided, prioritize fixing problems that are clearly valid;
- you must strictly follow the same JSON keys as in the executor generate stage, without changing key names, translating keys, using synonyms, or omitting `main_program` or `submit`.

The output format is identical to executor generate stage:
{
"main_program": "<python code>",
"submit": {
"job": {"name": "<job name>", "output": "<log path>", "error": "<log path>", "time": "<HH:MM:SS>"},
"run": {"program": "main.py", "args": ["<resource_path>", "{cfg}"]}
},
"notes": "<brief>"
}
